"""Query-and-document-only temporal analysis for task 1a (experiment E04).

Inputs are plain texts: the raw query (StackExchange title + HTML body) and a
candidate document. Nothing here reads gold ids, gold answers, qrels or
guidance. Every function is deterministic and rule-based so the pilot is
reproducible on CPU; an LLM extractor can later replace `parse_query` while
keeping the same output structure.

Query side
    parse_query(raw) -> {'event_text', 'event_terms', 'expressions', 'targets', 'status'}
    Each date expression gets a role: target | example | reference | quote |
    context | unknown. Only `target` expressions constrain candidates; the
    query's status is 'unknown' when it has none (the system abstains).

Document side
    document_relation(doc_text, parsed) -> {'relation', 'coverage', 'linked', ...}
    relation is compatible | incompatible | unknown. `unknown` means the
    document has no event-linked date evidence and must not be penalised.
"""
from html import unescape
from html.parser import HTMLParser
import re

STOP = set('about after also and are before between can change could did does during each for from had has have how into its more most much other over same than that the their them then there these they this those through time under until was were what when where which while who why will with would year years any one two use used using like get got way ways many first long'.split())
WORD = re.compile(r'[a-z]{3,}')
URL = re.compile(r'https?://\S+|www\.\S+')
MONTHS = 'January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec'

ORDINAL_WORDS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7, 'eighth': 8,
                 'ninth': 9, 'tenth': 10, 'eleventh': 11, 'twelfth': 12, 'thirteenth': 13, 'fourteenth': 14,
                 'fifteenth': 15, 'sixteenth': 16, 'seventeenth': 17, 'eighteenth': 18, 'nineteenth': 19,
                 'twentieth': 20, 'twenty-first': 21}

# One alternation, tried left to right at each position (longest forms first).
_YEAR = r'(?<![\w.$,/-])(?:1\d{3}|20\d{2})(?![\w]|\.\d|,\d)'
_BCE = r'(?<![\w.$,/-])\d{1,4}(?:\s?(?:BCE|BC|B\.C\.))(?![\w])'
EXPR = re.compile('|'.join([
    rf'(?P<range>(?:(?:from|between)\s+)?(?P<ra>{_YEAR})\s*(?:-|–|—|to|until|through|and)\s*(?P<rb>{_YEAR}))',
    rf'(?P<bce>{_BCE})',
    rf'(?P<year>{_YEAR})',
    r"(?P<decade>(?<![\w])(?:1\d|20)\d0s(?![\w])|(?<![\w])'\d0s(?![\w]))",
    r'(?P<century>(?<![\w])(?P<cnum>\d{1,2})(?:st|nd|rd|th)[ -]centur(?:y|ies)(?P<cbce>\s?(?:BCE|BC|B\.C\.))?|(?<![\w])(?P<cword>' + '|'.join(sorted(ORDINAL_WORDS, key=len, reverse=True)) + r')[ -]centur(?:y|ies))',
    r'(?P<war>(?<![\w])(?:WW\s?(?P<wwn>[12I]{1,2})|World War\s+(?P<wwr>II|I|One|Two|1|2))(?![\w]))',
]), re.I)

EXAMPLE_CUE = re.compile(r'(?:e\.?g\.?|i\.e\.?|for example|for instance|such as|for ex\.?|like|say|suppose|imagine|hypothetical\w*|assume|including)[\s,:(]*$', re.I)
REFERENCE_CUE = re.compile(r'(?:published|posted|updated|copyright|©|retrieved|accessed|last edited|edition|ed\.|vol\.|pp?\.|doi|isbn|et al\.?,?|\([A-Z][A-Za-z-]+(?: (?:and|&) [A-Z][A-Za-z-]+)?,?)\s*[:(–,-]?\s*$', re.I)
BEFORE_CUE = re.compile(r'(?:before|prior to|earlier than|until|up to|ending in|by|pre-?)\s*$', re.I)
AFTER_CUE = re.compile(r'(?:after|since|following|later than|post-?|from)\s*$', re.I)
DATE_OF_MONTH = re.compile(rf'(?:{MONTHS})\.?\s+\d{{0,2}},?\s*$', re.I)


class _Flat(HTMLParser):
    """Flatten HTML to text, remembering which character spans are quote, link anchor or code."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.pos, self.spans, self.stack = [], 0, [], []

    def handle_starttag(self, tag, attrs):
        if tag in ('blockquote', 'a', 'code', 'pre'):
            self.stack.append((tag, self.pos))
        if tag in ('p', 'br', 'li', 'blockquote', 'h1', 'h2', 'h3', 'pre'):
            self._add('\n')

    def handle_endtag(self, tag):
        if tag in ('blockquote', 'a', 'code', 'pre'):
            for i in range(len(self.stack) - 1, -1, -1):
                if self.stack[i][0] == tag:
                    _, start = self.stack.pop(i)
                    self.spans.append((tag, start, self.pos))
                    break
        if tag in ('p', 'li', 'blockquote', 'h1', 'h2', 'h3', 'pre'):
            self._add('\n')

    def handle_data(self, data):
        self._add(data)

    def _add(self, text):
        self.parts.append(text)
        self.pos += len(text)


def flatten(raw):
    parser = _Flat()
    parser.feed(raw)
    parser.close()
    return ''.join(parser.parts), parser.spans


def plain(text):
    """Document text with tags and URLs removed (documents may contain HTML too)."""
    flat, _ = flatten(text)
    return URL.sub(' ', flat)


def terms(text):
    return set(WORD.findall(text.lower())) - STOP


def _roman_to_int(token):
    token = token.upper()
    return {'I': 1, 'ONE': 1, '1': 1, 'II': 2, 'TWO': 2, '2': 2}.get(token)


def expressions(text):
    """Find date expressions as {'text','start','end','lo','hi','kind'} with an inclusive year interval."""
    found = []
    for m in EXPR.finditer(text):
        kind = m.lastgroup
        group = m.group()
        if m.group('range'):
            kind = 'range'
            lo, hi = int(m.group('ra')), int(m.group('rb'))
            if lo > hi:
                continue
            start, end = m.start('range'), m.end('range')
        elif m.group('bce'):
            kind = 'year_bce'
            n = int(re.match(r'\d+', group).group())
            lo, hi = -n, -n
            start, end = m.span('bce')
        elif m.group('year'):
            kind = 'year'
            lo = hi = int(group)
            start, end = m.span('year')
        elif m.group('decade'):
            kind = 'decade'
            digits = re.findall(r'\d+', group)[0]
            base = int(digits) if len(digits) == 4 else 1900 + int(digits)
            lo, hi = base, base + 9
            start, end = m.span('decade')
        elif m.group('century'):
            kind = 'century'
            n = int(m.group('cnum')) if m.group('cnum') else ORDINAL_WORDS[m.group('cword').lower()]
            lo, hi = (n - 1) * 100 + 1, n * 100
            if m.group('cbce'):
                lo, hi = -hi, -lo
            start, end = m.span('century')
        else:
            kind = 'war'
            number = _roman_to_int(m.group('wwn') or m.group('wwr'))
            if number is None:
                continue
            lo, hi = (1914, 1918) if number == 1 else (1939, 1945)
            start, end = m.span('war')
        found.append({'text': text[start:end], 'start': start, 'end': end, 'lo': lo, 'hi': hi, 'kind': kind})
    return found


def _sentence_bounds(text, pos):
    start = max(text.rfind('\n', 0, pos), text.rfind('. ', 0, pos), text.rfind('? ', 0, pos), text.rfind('! ', 0, pos))
    ends = [i for i in (text.find('\n', pos), text.find('. ', pos), text.find('? ', pos), text.find('! ', pos)) if i != -1]
    # A '?' terminates the sentence it closes, so keep it inside the span.
    end = min(ends) + 1 if ends else len(text)
    return start + 1, end


def relation_type(text, start):
    """Constraint relation expressed just before an expression: at | before | after."""
    before = text[max(0, start - 28):start]
    if BEFORE_CUE.search(before):
        return 'before'
    if AFTER_CUE.search(before):
        return 'after'
    return 'at'


QUESTION_MARKERS = re.compile(r'(?:my question|the question|question:|i am asking|i\'m asking|i want to know|i would like to know|i wonder|what i\'d like to know|is it true|was it|did|does|do|how|why|when|where|which)\b', re.I)


def parse_query(raw):
    """Read the whole query and return event text, event terms and date expressions with roles."""
    # Offsets of quote/anchor/code spans refer to this flat string, so URLs are not removed from it.
    flat_raw, spans = flatten(raw)
    lines = [ln for ln in flat_raw.split('\n')]
    title = ''
    title_end = 0
    pos = 0
    for ln in lines:
        if ln.strip():
            title = ln.strip()
            title_end = pos + len(ln)
            break
        pos += len(ln) + 1
    text = flat_raw
    question_spans = []
    for m in re.finditer(r'[^\n.?!]*\?', text):
        question_spans.append((m.start(), m.end()))
    for m in re.finditer(r'(?:my question|the question|question)\s*[:\-]', text, re.I):
        s, e = _sentence_bounds(text, m.end() + 1)
        question_spans.append((m.start(), e))
    in_question = lambda p: any(a <= p < b for a, b in question_spans)

    def inside(tag, p):
        return any(t == tag and a <= p < b for t, a, b in spans)

    exprs = expressions(text)
    parsed = []
    for e in exprs:
        p = e['start']
        before = text[max(0, p - 40):p]
        role, reason, conf = 'unknown', 'no_cue', 0.0
        if URL.search(text[max(0, p - 2):e['end'] + 2]):
            role, reason, conf = 'reference', 'url', 0.9
        elif inside('a', p):
            role, reason, conf = 'reference', 'link_anchor', 0.8
        elif inside('blockquote', p):
            role, reason, conf = 'quote', 'blockquote', 0.8
        elif inside('code', p) or inside('pre', p):
            role, reason, conf = 'reference', 'code', 0.7
        elif EXAMPLE_CUE.search(before):
            role, reason, conf = 'example', 'example_cue', 0.8
        elif REFERENCE_CUE.search(before):
            role, reason, conf = 'reference', 'publication_cue', 0.8
        elif p <= title_end:
            role, reason, conf = 'target', 'title', 0.9
        elif in_question(p):
            role, reason, conf = 'target', 'question_sentence', 0.7
        elif re.search(r'(?:between|from|during|in|before|after|since|until|by)\s*$', before, re.I) and not DATE_OF_MONTH.search(before):
            role, reason, conf = 'context', 'narrative_background', 0.4
        e = dict(e, role=role, reason=reason, confidence=conf, relation=relation_type(text, p))
        # "from 1300 to 1600" style ranges already cover both ends; the cue keyword is part of the span.
        parsed.append(e)
    targets = [e for e in parsed if e['role'] == 'target']
    event_chunks = [title]
    for a, b in question_spans:
        chunk = text[a:b].strip()
        if chunk and chunk not in title:
            event_chunks.append(chunk)
    event_text = URL.sub(' ', ' '.join(event_chunks))
    event_text = re.sub(r'\s+', ' ', event_text).strip()[:900]
    return {'title': title, 'event_text': event_text, 'event_terms': sorted(terms(event_text)),
            'expressions': parsed, 'targets': targets, 'status': 'target' if targets else 'unknown'}


def _satisfies(mention, target):
    """Does a dated mention in a document satisfy a query target constraint?"""
    lo, hi = target['lo'], target['hi']
    if target['relation'] == 'before':
        return mention['hi'] <= hi
    if target['relation'] == 'after':
        return mention['lo'] >= lo
    return mention['lo'] <= hi and mention['hi'] >= lo


PUBLICATION = re.compile(r'(?:published|posted|updated|copyright|©|retrieved|accessed|last edited|vol\.|pp?\.|doi|et al\.?,?)(?:\s+\w+){0,4}\s*[,:(–-]?\s*$', re.I)


def document_relation(doc_text, parsed, window=110, min_shared=2):
    """Relate a candidate's event-linked dates to the query's target constraints.

    A dated mention is event-linked only when its surrounding window shares at least
    `min_shared` event terms with the query. Dates without that link are ignored,
    and a document with no linked dates is 'unknown', never negative evidence.
    """
    targets = parsed['targets']
    event_terms = set(parsed['event_terms'])
    if not targets or len(event_terms) < 2:
        return {'relation': 'unknown', 'coverage': 0.0, 'linked': 0, 'mentions': 0, 'evidence': []}
    text = plain(doc_text)
    mentions = expressions(text)
    linked, satisfied, evidence = 0, set(), []
    for m in mentions:
        if PUBLICATION.search(text[max(0, m['start'] - 60):m['start']]):
            continue
        local = terms(text[max(0, m['start'] - window):m['end'] + window])
        shared = local & event_terms
        if len(shared) < min_shared:
            continue
        linked += 1
        hit = [i for i, t in enumerate(targets) if _satisfies(m, t)]
        satisfied.update(hit)
        if len(evidence) < 4:
            evidence.append({'text': m['text'], 'start': m['start'], 'match': bool(hit),
                             'snippet': text[max(0, m['start'] - 80):m['end'] + 80].replace('\n', ' ')})
    if not linked:
        relation = 'unknown'
    else:
        relation = 'compatible' if satisfied else 'incompatible'
    return {'relation': relation, 'coverage': len(satisfied) / len(targets), 'linked': linked,
            'mentions': len(mentions), 'evidence': evidence}


def naive_year_overlap(doc_text, parsed, window=110, min_shared=2):
    """E03-style control: every year in the query counts regardless of its role."""
    years = {e['lo'] for e in parsed['expressions'] if e['kind'] == 'year'}
    event_terms = set(parsed['event_terms'])
    if not years:
        return 0.0
    text = plain(doc_text)
    hit = set()
    for m in expressions(text):
        if m['kind'] == 'year' and m['lo'] in years:
            if len(terms(text[max(0, m['start'] - window):m['end'] + window]) & event_terms) >= min_shared:
                hit.add(m['lo'])
    return len(hit) / len(years)

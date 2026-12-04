"""E05 LLM query extractor: prompt, JSON schema, validation and conversion (query-only, GPU-free).

The LLM sees only the rendered query (title + body). It never receives documents, gold ids, gold
answers, qrels or guidance. Everything the model returns is validated against the query text: a
time expression must be a verbatim substring of the query, years must be plausible integers, and an
unusable answer degrades to 'unknown' (abstain) rather than guessing.

`to_parsed` converts a validated extraction into the same structure produced by the rule-based
`temporal_query_1a.parse_query`, so `document_relation` and the E04 evaluation can be reused as is.
"""
import json
import re

from temporal_query_1a import URL, flatten, terms

ROLES = ('target', 'example', 'context', 'reference', 'quote', 'unknown')
RELATIONS = ('at', 'before', 'after', 'between', 'unknown')
QUESTION_TYPES = ('locate_event', 'before_after_during', 'evolution_or_comparison', 'origin_or_first',
                  'cause_in_period', 'analogy', 'duration_or_frequency', 'other')
CONFIDENCE = ('low', 'medium', 'high')
MAX_CHARS = 6000
YEAR_MIN, YEAR_MAX = -3000, 2100

SCHEMA = {
    'type': 'object',
    'properties': {
        'target_event': {'type': 'string', 'maxLength': 400},
        'entities': {'type': 'array', 'items': {'type': 'string', 'maxLength': 80}, 'maxItems': 8},
        'question_type': {'type': 'string', 'enum': list(QUESTION_TYPES)},
        'no_date_needed': {'type': 'boolean'},
        'time_expressions': {
            'type': 'array', 'maxItems': 8,
            'items': {
                'type': 'object',
                'properties': {
                    'text': {'type': 'string', 'maxLength': 80},
                    'role': {'type': 'string', 'enum': list(ROLES)},
                    'start_year': {'type': ['integer', 'null']},
                    'end_year': {'type': ['integer', 'null']},
                    'relation': {'type': 'string', 'enum': list(RELATIONS)},
                    'confidence': {'type': 'string', 'enum': list(CONFIDENCE)},
                },
                'required': ['text', 'role', 'start_year', 'end_year', 'relation', 'confidence'],
                'additionalProperties': False,
            },
        },
    },
    'required': ['target_event', 'entities', 'question_type', 'no_date_needed', 'time_expressions'],
    'additionalProperties': False,
}

INSTRUCTIONS = """You analyse a question posted on a Stack Exchange history or economics site. Read the WHOLE post (title and body) and describe what evidence a good answer needs. Output one line of JSON only.

Fields:
- target_event: one sentence (max 40 words) naming the event, process or phenomenon the answer must document. Do not copy background the asker already knows.
- entities: main people, places, institutions, products (max 8).
- question_type: locate_event | before_after_during | evolution_or_comparison | origin_or_first | cause_in_period | analogy | duration_or_frequency | other.
- no_date_needed: true when no date or period restricts which evidence is useful.
- time_expressions: every explicit date or period in the post (years, ranges, decades, centuries, named wars such as WW2). For each:
  - text: copy it EXACTLY as written in the post.
  - role: "target" = the asked-about time or a restriction on the evidence (e.g. "in 1933", "before 1450", "during WW2"); "example" = offered as an illustration or sample; "context" = background that the asker already states and is not the object of the question; "reference" = citation, publication or link date; "quote" = inside a quoted passage (lines starting with ">"); "unknown" = you cannot tell.
  - start_year / end_year: integers (negative for BCE) or null when it cannot be resolved. A single year has equal start and end. A century or period gets its first and last year.
  - relation: at | before | after | between | unknown (how the evidence time relates to this expression).
  - confidence: low | medium | high.
Never use today's date: leave years null for "currently", "recent", "nowadays". When unsure of a role use "unknown"."""

EXAMPLES = """Example 1
POST:
TITLE: Did the Hanseatic League tax grain exports from Danzig before 1450?
BODY: I read in a 1998 article that merchants avoided tolls. Take e.g. the 1410 war, when ships were requisitioned. I only want evidence for the period before 1450.
JSON: {"target_event":"Taxation of grain exports from Danzig by the Hanseatic League before 1450","entities":["Hanseatic League","Danzig"],"question_type":"before_after_during","no_date_needed":false,"time_expressions":[{"text":"before 1450","role":"target","start_year":null,"end_year":1450,"relation":"before","confidence":"high"},{"text":"1998","role":"reference","start_year":1998,"end_year":1998,"relation":"unknown","confidence":"high"},{"text":"1410","role":"example","start_year":1410,"end_year":1410,"relation":"unknown","confidence":"medium"}]}

Example 2
POST:
TITLE: Why did medieval builders use flying buttresses?
BODY: Cathedrals such as Notre-Dame (begun 1163) have them. What problem did they solve?
JSON: {"target_event":"Structural reasons medieval builders used flying buttresses","entities":["flying buttresses","Notre-Dame"],"question_type":"cause_in_period","no_date_needed":true,"time_expressions":[{"text":"1163","role":"example","start_year":1163,"end_year":1163,"relation":"unknown","confidence":"medium"}]}

Example 3
POST:
TITLE: How did wheat prices change between 1840 and 1860 in Britain?
BODY: I know prices rose after the 1846 repeal, but was the trend lasting?
JSON: {"target_event":"Evolution of British wheat prices from 1840 to 1860","entities":["wheat","Britain"],"question_type":"evolution_or_comparison","no_date_needed":false,"time_expressions":[{"text":"between 1840 and 1860","role":"target","start_year":1840,"end_year":1860,"relation":"between","confidence":"high"},{"text":"1846","role":"context","start_year":1846,"end_year":1846,"relation":"unknown","confidence":"medium"}]}"""


def render_query(raw):
    """Plain text for the model: HTML flattened, quotes marked with '>', URLs removed, capped length."""
    def quote(match):
        text, _ = flatten(match.group(1))
        return '\n' + '\n'.join('> ' + line.strip() for line in text.split('\n') if line.strip()) + '\n'
    raw = re.sub(r'<blockquote[^>]*>(.*?)</blockquote>', quote, raw, flags=re.S | re.I)
    text, _ = flatten(raw)
    text = URL.sub(' ', text)
    lines = [re.sub(r'[ \t]+', ' ', line).strip() for line in text.split('\n')]
    lines = [line for line in lines if line]
    if not lines:
        return {'text': '', 'truncated': False, 'chars': 0}
    body = '\n'.join(lines[1:])
    rendered = f'TITLE: {lines[0]}\nBODY: {body}'
    return {'text': rendered[:MAX_CHARS], 'truncated': len(rendered) > MAX_CHARS, 'chars': len(rendered)}


def build_prompt(rendered_text):
    return f'{INSTRUCTIONS}\n\n{EXAMPLES}\n\nNow the real post.\nPOST:\n{rendered_text}\nJSON:'


def _norm(text):
    return re.sub(r'\s+', ' ', text).strip().lower()


def parse_and_validate(raw_output, rendered_text):
    """Return (extraction | None, issues). None means unusable output (the query abstains)."""
    issues = []
    try:
        data = json.loads(raw_output.strip().removeprefix('```json').removesuffix('```').strip())
    except (ValueError, AttributeError):
        return None, ['invalid_json']
    if not isinstance(data, dict):
        return None, ['not_an_object']
    event = data.get('target_event')
    if not isinstance(event, str) or not event.strip():
        return None, ['missing_target_event']
    out = {'target_event': event.strip()[:400],
           'entities': [e for e in data.get('entities', []) if isinstance(e, str)][:8] if isinstance(data.get('entities'), list) else [],
           'question_type': data.get('question_type') if data.get('question_type') in QUESTION_TYPES else 'other',
           'no_date_needed': bool(data.get('no_date_needed', False)), 'time_expressions': []}
    haystack = _norm(rendered_text)
    items = data.get('time_expressions')
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get('text'), str):
            issues.append('bad_expression')
            continue
        expr = {'text': item['text'].strip(), 'role': item.get('role') if item.get('role') in ROLES else 'unknown',
                'relation': item.get('relation') if item.get('relation') in RELATIONS else 'unknown',
                'confidence': item.get('confidence') if item.get('confidence') in CONFIDENCE else 'low',
                'start_year': None, 'end_year': None, 'issues': []}
        for key in ('start_year', 'end_year'):
            value = item.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                if value is not None:
                    expr['issues'].append(f'{key}_not_integer')
            elif YEAR_MIN <= value <= YEAR_MAX:
                expr[key] = value
            else:
                expr['issues'].append(f'{key}_out_of_range')
        if None not in (expr['start_year'], expr['end_year']) and expr['start_year'] > expr['end_year']:
            expr['issues'].append('inverted_interval')
            expr['start_year'] = expr['end_year'] = None
        if not expr['text'] or _norm(expr['text']) not in haystack:
            expr['issues'].append('text_not_in_query')   # hallucinated or paraphrased: cannot be trusted as a target
            expr['role'] = 'unknown'
        out['time_expressions'].append(expr)
        issues.extend(expr['issues'])
    return out, issues


def to_parsed(extraction, rule_parsed=None, max_span_years=None, min_confidence='low'):
    """Build the structure used by `document_relation`. Abstains ('unknown') without a usable target.

    max_span_years drops broad periods (e.g. 'WW2', '18th century') when set; min_confidence keeps
    only targets at or above that level.
    """
    if extraction is None:
        return {'title': '', 'event_text': (rule_parsed or {}).get('event_text', ''), 'event_terms': (rule_parsed or {}).get('event_terms', []),
                'expressions': [], 'targets': [], 'status': 'unknown', 'llm_status': 'invalid'}
    rank = {c: i for i, c in enumerate(CONFIDENCE)}
    targets = []
    for e in extraction['time_expressions']:
        lo, hi = e['start_year'], e['end_year']
        if e['role'] != 'target' or rank[e['confidence']] < rank[min_confidence]:
            continue
        if lo is None and hi is None:
            continue
        lo = hi if lo is None else lo
        hi = lo if hi is None else hi
        if e['relation'] == 'before' and e['end_year'] is None:
            continue
        if max_span_years is not None and hi - lo + 1 > max_span_years:
            continue
        relation = {'between': 'at', 'unknown': 'at'}.get(e['relation'], e['relation'])
        targets.append({'text': e['text'], 'lo': lo, 'hi': hi, 'kind': 'llm', 'role': 'target', 'relation': relation,
                        'confidence': e['confidence']})
    event_text = extraction['target_event']
    return {'title': '', 'event_text': event_text, 'event_terms': sorted(terms(event_text + ' ' + ' '.join(extraction['entities']))),
            'expressions': extraction['time_expressions'], 'targets': targets,
            'status': 'target' if targets else 'unknown', 'llm_status': 'ok'}

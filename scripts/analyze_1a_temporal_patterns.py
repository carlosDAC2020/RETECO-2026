"""Train-only descriptive audit; annotations never become retrieval features."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

from experiment_1a_rrf import read_qrels, read_trec
from experiment_1a_weighted_rrf import source
from experiment_1a_temporal import clean, words, YEAR

PATTERNS = {
    'year_1000_2099': YEAR.pattern,
    'century_decade': r'\b(?:\d{1,2}(?:st|nd|rd|th)[ -]centur\w*|\d{3}0s|centuries)\b',
    'bce_ce': r'\b(?:BCE|BC|B\.C\.|AD|CE)\b',
    'order_boundary': r'\b(?:before|after|prior to|until|since|earlier|later|preceded|followed)\b',
    'period': r'\b(?:during|between|throughout|era|period|reign|medieval|ancient)\b',
    'origin_first': r'\b(?:first|earliest|origin\w*|began|beginning|started|invented|introduced)\b',
    'change_comparison': r'\b(?:chang\w*|evol\w*|declin\w*|increas\w*|decreas\w*|compar\w*|differ\w*|transition\w*)\b',
    'duration_frequency': r'\b(?:how long|duration|how often|frequency|lasted|lasting)\b',
    'relative_present': r'\b(?:today|currently|now|recent\w*|last year|this year|modern)\b',
    'explanation': r'\b(?:why|how|because|reason\w*|caus\w*)\b',
}
RX = {k: re.compile(v, re.I) for k, v in PATTERNS.items()}


def rows(path):
    with path.open(encoding='utf-8') as f:
        yield from map(json.loads, f)


def flags(text):
    return {k: bool(r.search(text)) for k, r in RX.items()}


def pair_features(query, doc):
    terms = words(query)
    years = set(YEAR.findall(query))
    docyears = set(YEAR.findall(doc))
    shared = years & docyears
    qt = re.findall(r'\w+', query.lower())
    dt = re.findall(r'\w+', doc.lower())
    qgrams = {tuple(qt[i:i+8]) for i in range(len(qt)-7)}
    copied = {tuple(dt[i:i+8]) for i in range(len(dt)-7) if tuple(dt[i:i+8]) in qgrams}
    local = set()
    for match in YEAR.finditer(doc):
        if match.group() in years and len(words(doc[max(0, match.start()-110):match.end()+110]) & terms) >= 2:
            local.add(match.group())
    return {'term_coverage': len(terms & words(doc))/max(1, len(terms)),
            'year_coverage': len(shared)/len(years) if years else None,
            'local_year_coverage': len(local)/len(years) if years else None,
            'query_8gram_coverage': len(copied)/len(qgrams) if qgrams else None,
            'log_characters': math.log1p(len(doc)),
            'any_temporal_cue': float(any(v for k, v in flags(doc).items() if k != 'explanation'))}


def snippet(query, doc):
    # Readable evidence window, not a model-selected or gold-informed span.
    terms = words(query)
    windows = [(i, doc[i:i+900]) for i in range(0, len(doc), 650)]
    if not windows:
        return {'offset': 0, 'text': ''}
    i, text = max(windows, key=lambda p: (len(words(p[1]) & terms), -p[0]))
    return {'offset': i, 'text': text}


def audit(data, domain, out):
    directory = data/'track1_tempo'/domain
    _, dense = source(domain, '512_64', 'train')
    ranking = read_trec(dense)
    qrels = read_qrels(directory/'qrels_train.txt')
    examples = {r['id']: r for r in rows(directory/'examples_train.jsonl')}
    guidance = {r['id']: r for r in rows(directory/'guidance_train.jsonl')}
    assert set(ranking) == set(qrels) == set(examples)
    wanted = {doc for q in ranking for doc, rel in qrels[q].items() if rel > 0}
    wanted.update(doc for rr in ranking.values() for doc, _ in rr[:10])
    docs = {}
    corpus_hash = hashlib.sha256()
    with (directory/'documents.jsonl').open('rb') as f:
        for line in f:
            corpus_hash.update(line)
            row = json.loads(line)
            if row['id'] in wanted:
                docs[row['id']] = clean(row['content'])
    assert wanted == set(docs), 'Missing corpus documents'
    cases = []
    contrasts = []
    for q in sorted(ranking):
        query = clean(examples[q]['query'])
        head = query.strip().splitlines()[0].split('?', 1)[0]
        gold = {doc for doc, rel in qrels[q].items() if rel > 0}
        assert gold == set(examples[q]['gold_ids'])
        ranks = {doc: i for i, (doc, _) in enumerate(ranking[q], 1)}
        hit10 = len(gold & {d for d, _ in ranking[q][:10]})
        hit100 = len(gold & ranks.keys())
        group = 'hit_top10' if hit10 else ('miss_top10' if hit100 else 'miss_top100')
        guide = guidance.get(q, {}).get('query_guidance', {})
        gold_records = [{'doc_id': d, 'rank': ranks.get(d), 'features': pair_features(query, docs[d]),
                         'excerpt': snippet(query, docs[d])} for d in sorted(gold)]
        distractors = [{'doc_id': d, 'rank': ranks[d], 'features': pair_features(query, docs[d]),
                        'excerpt': snippet(query, docs[d])} for d, _ in ranking[q][:10] if d not in gold]
        case = {'domain': domain, 'query_id': q, 'query': query, 'group': group,
                'gold_count': len(gold), 'gold_top10': hit10, 'gold_top100': hit100,
                'head_flags': flags(head), 'full_flags': flags(query),
                'head_years': sorted(set(YEAR.findall(head))), 'full_years': sorted(set(YEAR.findall(query))),
                'guidance_diagnostic_only': guide,
                'gold_annotations_diagnostic_only': guidance.get(q, {}).get('gold_passage_annotations', []),
                'gold': gold_records, 'top10_not_marked_relevant': distractors}
        cases.append(case)
        # Compare means WITHIN each query so queries with many golds do not dominate.
        # Retrieved relevant documents only: meaningful contrast for reranking candidates.
        retrieved = [r for r in gold_records if r['rank'] is not None]
        if retrieved and distractors:
            for feature in retrieved[0]['features']:
                a = [r['features'][feature] for r in retrieved if r['features'][feature] is not None]
                b = [r['features'][feature] for r in distractors if r['features'][feature] is not None]
                if a and b:
                    contrasts.append({'query_id': q, 'group': group, 'feature': feature,
                                      'gold_mean': mean(a), 'unmarked_mean': mean(b), 'delta': mean(a)-mean(b)})
    with (out/f'{domain}_cases.jsonl').open('w', encoding='utf-8') as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False)+'\n')
    stats = {'queries': len(cases), 'documents_read_for_pairs': len(docs),
             'groups': dict(Counter(c['group'] for c in cases)),
             'guidance_coverage': len(set(guidance) & set(examples)),
             'years_only_in_body': sum(bool(c['full_years']) and not c['head_years'] for c in cases),
             'patterns': {}, 'annotation_labels': {}, 'paired_contrasts': {}}
    for key in PATTERNS:
        selected = [c for c in cases if c['full_flags'][key]]
        stats['patterns'][key] = {'full_queries': len(selected), 'head_queries': sum(c['head_flags'][key] for c in cases),
            'groups': dict(Counter(c['group'] for c in selected)),
            'gold_docs_with_same_cue_query_macro': mean(mean(float(flags(docs[g['doc_id']])[key]) for g in c['gold']) for c in selected) if selected else None}
    for key in ('temporal_intent', 'temporal_reasoning_class_primary', 'expected_granularity'):
        counts = Counter(c['guidance_diagnostic_only'].get(key, 'missing') for c in cases)
        stats['annotation_labels'][key] = dict(counts.most_common())
    for group in ('all', 'miss_top10'):
        stats['paired_contrasts'][group] = {}
        for feature in ('term_coverage', 'year_coverage', 'local_year_coverage', 'query_8gram_coverage', 'log_characters', 'any_temporal_cue'):
            selected = [r for r in contrasts if r['feature'] == feature and (group == 'all' or r['group'] == group)]
            if selected:
                stats['paired_contrasts'][group][feature] = {'queries': len(selected),
                    'gold_mean': mean(r['gold_mean'] for r in selected),
                    'unmarked_mean': mean(r['unmarked_mean'] for r in selected),
                    'positive': sum(r['delta'] > 1e-9 for r in selected),
                    'negative': sum(r['delta'] < -1e-9 for r in selected),
                    'ties': sum(abs(r['delta']) <= 1e-9 for r in selected)}
    stats['copy_diagnostic'] = {group: {
        'queries': sum(c['group'] == group for c in cases),
        'unmarked_top10_with_at_least_half_query_8grams': sum(any((r['features']['query_8gram_coverage'] or 0) >= .5 for r in c['top10_not_marked_relevant']) for c in cases if c['group'] == group),
        'retrieved_gold_with_at_least_half_query_8grams': sum(any(r['rank'] is not None and (r['features']['query_8gram_coverage'] or 0) >= .5 for r in c['gold']) for c in cases if c['group'] == group)
        } for group in ('hit_top10', 'miss_top10', 'miss_top100')}
    stats['inputs'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      (dense, directory/'qrels_train.txt', directory/'examples_train.jsonl', directory/'guidance_train.jsonl')}
    stats['inputs']['documents.jsonl'] = corpus_hash.hexdigest()
    # Fixed diverse sample, one case per annotation class and group, ordered by hash.
    sample = []
    for group in ('miss_top10', 'hit_top10', 'miss_top100'):
        used = set()
        for c in sorted((c for c in cases if c['group'] == group), key=lambda c: hashlib.sha256(c['query_id'].encode()).hexdigest()):
            label = c['guidance_diagnostic_only'].get('temporal_reasoning_class_primary', 'missing')
            if label in used:
                continue
            used.add(label)
            sample.append(c)
            if len(used) == 4:
                break
    (out/f'{domain}_review_sample.json').write_text(json.dumps(sample, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('/data/reteco_v1_1'))
    parser.add_argument('--out', type=Path, default=Path('runs/analysis/temporal_patterns_1a'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'split': 'train',
              'patterns': PATTERNS, 'limitations': ['Descriptive regex proxies, not semantic temporal classification',
              'Unmarked documents may be relevant; no claim of true negatives',
              'Guidance is diagnostic only and is not assumed to be independently verified',
              'All document text used; candidate rankings used head queries and max-chunk similarity',
              'No dev access, no reranking, no measured quality improvement'], 'domains': {}}
    for domain in ('economics', 'history'):
        result['domains'][domain] = audit(args.data, domain, args.out)
        print(domain, json.dumps(result['domains'][domain], ensure_ascii=False), flush=True)
    (args.out/'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

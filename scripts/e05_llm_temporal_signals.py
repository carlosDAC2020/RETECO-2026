"""E05 step 3 (CPU, local): temporal signals from LLM-extracted query constraints, reusing E04 reranker scores.

Reads the extractor output (query-only), the E04 pairs/temporal inputs and candidate document text.
Writes one inputs directory per variant that `e04_evaluate.py --inputs <dir>` can consume unchanged.
The reranker scores stay those of E04 (same event_text and passages), so C - B isolates the effect of
swapping the rule-based temporal constraints for LLM-extracted ones.

Variants (selected on train, never on dev):
  all             every extracted target
  narrow10        targets spanning at most 10 years (drops 'WW2', '18th century', ...)
  narrow10_med    narrow targets with medium or high confidence
Gold, qrels and guidance are not read.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

from e04_llm_schema import parse_and_validate, to_parsed, render_query  # noqa: F401  (render_query documents the input contract)
from temporal_query_1a import document_relation

VARIANTS = {'all': dict(max_span_years=None, min_confidence='low'),
            'narrow10': dict(max_span_years=10, min_confidence='low'),
            'narrow10_med': dict(max_span_years=10, min_confidence='medium')}


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=('train', 'dev'), required=True)
    ap.add_argument('--extractions', type=Path, required=True)
    ap.add_argument('--llm-inputs', type=Path, default=Path('runs/experiments/task_1a/e04/llm_inputs/queries.jsonl'))
    ap.add_argument('--e04-inputs', type=Path)
    ap.add_argument('--data', type=Path, default=Path('/data/reteco_v1_1'))
    ap.add_argument('--out', type=Path, default=Path('runs/experiments/task_1a/e04'))
    ap.add_argument('--limit-queries', type=int, default=0, help='testing only: process the first N queries')
    args = ap.parse_args()
    base = args.e04_inputs or args.out / f'inputs_{args.split}'
    rendered = {r['key']: r['text'] for r in rows(args.llm_inputs) if r['split'] == args.split}
    extracted = {}
    for r in rows(args.extractions):
        if r['split'] == args.split:
            # Re-validate locally so the saved raw output, not a trusted flag, decides what is used.
            extracted[r['key']] = parse_and_validate(r['raw'], rendered[r['key']])[0]
    if set(extracted) != set(rendered):
        raise ValueError(f'{len(set(rendered) ^ set(extracted))} queries lack an extraction')
    rule_queries = {(r['domain'], r['query_id']): r for r in rows(base / 'queries.jsonl')}
    keep = sorted(rule_queries)[:args.limit_queries] if args.limit_queries else sorted(rule_queries)
    keep_set = set(keep)
    parsed = {name: {} for name in VARIANTS}
    stats = {name: Counter() for name in VARIANTS}
    for domain, qid in keep:
        ext = extracted[f'{domain}|{qid}']
        for name, cfg in VARIANTS.items():
            p = to_parsed(ext, rule_parsed=rule_queries[(domain, qid)], **cfg)
            parsed[name][(domain, qid)] = p
            stats[name][p['status']] += 1
    pairs = [p for p in rows(base / 'pairs.jsonl') if (p['domain'], p['query_id']) in keep_set]
    old = {r['pair_id']: r for r in rows(base / 'temporal.jsonl') if (r['domain'], r['query_id']) in keep_set}
    wanted = {}
    for p in pairs:
        wanted.setdefault(p['domain'], set()).add(p['doc_id'])
    docs = {}
    for domain, ids in wanted.items():
        with (args.data / 'track1_tempo' / domain / 'documents.jsonl').open(encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                if row['id'] in ids:
                    docs[(domain, row['id'])] = row['content'][:100_000]
        missing = ids - {d for (dm, d) in docs if dm == domain}
        if missing:
            raise ValueError(f'{len(missing)} candidates missing from {domain}')
    outs = {}
    for name in VARIANTS:
        d = args.out / f'inputs_{args.split}_llm_{name}'
        d.mkdir(parents=True, exist_ok=False)
        shutil.copy(base / 'pairs.jsonl', d / 'pairs.jsonl') if not args.limit_queries else (d / 'pairs.jsonl').write_text(
            ''.join(json.dumps(p, ensure_ascii=False) + '\n' for p in pairs), encoding='utf-8')
        outs[name] = ((d / 'temporal.jsonl').open('w', encoding='utf-8'), d)
        with (d / 'queries.jsonl').open('w', encoding='utf-8') as fq:
            for (domain, qid), p in parsed[name].items():
                fq.write(json.dumps({'domain': domain, 'query_id': qid, 'title': rule_queries[(domain, qid)]['title'],
                                     'event_text': p['event_text'], 'event_terms': p['event_terms'], 'expressions': p['expressions'],
                                     'targets': p['targets'], 'status': p['status'], 'llm_status': p['llm_status']}, ensure_ascii=False) + '\n')
    for p in pairs:
        text = docs[(p['domain'], p['doc_id'])]
        for name in VARIANTS:
            rel = document_relation(text, parsed[name][(p['domain'], p['query_id'])])
            outs[name][0].write(json.dumps({'pair_id': p['pair_id'], 'domain': p['domain'], 'query_id': p['query_id'], 'doc_id': p['doc_id'],
                                            'relation': rel['relation'], 'coverage': rel['coverage'], 'linked': rel['linked'],
                                            'mentions': rel['mentions'], 'evidence': rel['evidence'],
                                            # control N keeps the rule-based, role-blind year overlap from E04
                                            'naive_year_overlap': old[p['pair_id']]['naive_year_overlap']}, ensure_ascii=False) + '\n')
    for name, (handle, d) in outs.items():
        handle.close()
        print(name, dict(stats[name]), '->', d, flush=True)


if __name__ == '__main__':
    main()

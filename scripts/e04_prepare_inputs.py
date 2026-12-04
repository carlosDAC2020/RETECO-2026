"""E04 step 1 (CPU, local): build reranker inputs and temporal signals from saved Gemma rankings.

Reads, per domain and split, only: query text, saved EmbeddingGemma 300M 512/64 top-100 ranking
(scores/ranks) and candidate document text. It never opens qrels, gold ids/answers or guidance.

Outputs under --out/<split>/:
  pairs.jsonl     one row per (query, candidate): event_text, passage, gemma rank/score  -> GPU reranker input
  temporal.jsonl  one row per pair: query-role-aware relation, naive year overlap       -> local scoring
  queries.jsonl   parsed queries (event text, date expressions with roles, status)
  manifest.json   config and SHA-256 of every input/output
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from experiment_1a_rrf import read_trec
from experiment_1a_weighted_rrf import source
from temporal_query_1a import document_relation, naive_year_overlap, parse_query, plain, terms

DOMAINS = ('economics', 'history')
WINDOW_WORDS, STRIDE_WORDS, MAX_CHARS = 320, 160, 100_000


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def passage(doc_text, event_terms):
    """Best ~320-word window by event-term overlap (earliest on ties); short documents are kept whole."""
    words = re.sub(r'\s+', ' ', plain(doc_text[:MAX_CHARS])).split(' ')
    if len(words) <= WINDOW_WORDS:
        return ' '.join(words)
    wanted = set(event_terms)
    best, best_key = None, None
    for start in range(0, len(words), STRIDE_WORDS):
        window = words[start:start + WINDOW_WORDS]
        key = (len(terms(' '.join(window)) & wanted), -start)
        if best_key is None or key > best_key:
            best, best_key = window, key
        if start + WINDOW_WORDS >= len(words):
            break
    return ' '.join(best)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=('train', 'dev'), required=True)
    ap.add_argument('--depth', type=int, default=100)
    ap.add_argument('--data', type=Path, default=Path('/data/reteco_v1_1'))
    ap.add_argument('--out', type=Path, default=Path('runs/experiments/task_1a/e04'))
    args = ap.parse_args()
    out = args.out / f'inputs_{args.split}'
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'split': args.split, 'depth': args.depth,
                'candidate_source': 'EmbeddingGemma 300M 512/64 head, saved top 100',
                'passage': f'best {WINDOW_WORDS}-word window by event-term overlap, stride {STRIDE_WORDS}',
                'document_char_cap': MAX_CHARS, 'uses_gold_or_qrels_or_guidance': False, 'inputs': {}, 'domains': {}}
    n_pairs = 0
    with (out / 'pairs.jsonl').open('w', encoding='utf-8') as fp, (out / 'temporal.jsonl').open('w', encoding='utf-8') as ft, \
            (out / 'queries.jsonl').open('w', encoding='utf-8') as fq:
        for domain in DOMAINS:
            directory = args.data / 'track1_tempo' / domain
            _, dense = source(domain, '512_64', args.split)
            ranking = read_trec(dense)
            queries = {}
            with (directory / f'examples_{args.split}.jsonl').open(encoding='utf-8') as f:
                for line in f:
                    row = json.loads(line)
                    queries[row['id']] = parse_query(row['query'])  # only the `query` field is read
            if set(queries) != set(ranking):
                raise ValueError(f'Query IDs differ between examples and ranking for {domain}')
            wanted = {doc for rows in ranking.values() for doc, _ in rows[:args.depth]}
            docs, corpus_hash = {}, hashlib.sha256()
            with (directory / 'documents.jsonl').open('rb') as f:
                for line in f:
                    corpus_hash.update(line)
                    row = json.loads(line)
                    if row['id'] in wanted:
                        docs[row['id']] = row['content']
            if set(docs) != wanted:
                raise ValueError(f'{len(wanted - set(docs))} candidates missing from {domain} corpus')
            for qid in sorted(queries):
                parsed = queries[qid]
                fq.write(json.dumps({'domain': domain, 'query_id': qid, **parsed}, ensure_ascii=False) + '\n')
                for rank, (doc, score) in enumerate(ranking[qid][:args.depth], 1):
                    pid = f'{domain}|{qid}|{doc}'
                    fp.write(json.dumps({'pair_id': pid, 'domain': domain, 'query_id': qid, 'doc_id': doc,
                                         'event_text': parsed['event_text'], 'passage': passage(docs[doc], parsed['event_terms']),
                                         'gemma_rank': rank, 'gemma_score': score}, ensure_ascii=False) + '\n')
                    rel = document_relation(docs[doc][:MAX_CHARS], parsed)
                    ft.write(json.dumps({'pair_id': pid, 'domain': domain, 'query_id': qid, 'doc_id': doc,
                                         'relation': rel['relation'], 'coverage': rel['coverage'], 'linked': rel['linked'],
                                         'mentions': rel['mentions'], 'evidence': rel['evidence'],
                                         'naive_year_overlap': naive_year_overlap(docs[doc][:MAX_CHARS], parsed)}, ensure_ascii=False) + '\n')
                    n_pairs += 1
            manifest['inputs'][domain] = {'ranking': {str(dense): sha(dense)}, 'examples': sha(directory / f'examples_{args.split}.jsonl'),
                                         'documents.jsonl': corpus_hash.hexdigest()}
            manifest['domains'][domain] = {'queries': len(queries), 'candidate_docs': len(docs),
                                           'status_target': sum(q['status'] == 'target' for q in queries.values())}
            print(domain, manifest['domains'][domain], flush=True)
    manifest['pairs'] = n_pairs
    manifest['outputs'] = {name: sha(out / name) for name in ('pairs.jsonl', 'temporal.jsonl', 'queries.jsonl')}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(f'{n_pairs} pairs -> {out}', flush=True)


if __name__ == '__main__':
    main()

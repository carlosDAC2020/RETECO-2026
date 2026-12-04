"""E04 diagnostic (train only): what does a forced temporal signal change relative to B?

Applies lam>0 (not the selected value) to B on queries whose parser status is 'target' and lists
wins/losses with the date evidence. Gold/qrels are used only to label outcomes.
"""
import argparse
import json
from pathlib import Path

import pytrec_eval

from e04_evaluate import DOMAINS, METRICS, evaluate, load
from experiment_1a_rrf import read_qrels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scores', type=Path, required=True)
    ap.add_argument('--summary', type=Path, required=True, help='train summary.json with the selected B')
    ap.add_argument('--lam', type=float, default=0.5)
    ap.add_argument('--mu', type=float, default=0.0)
    ap.add_argument('--data', type=Path, default=Path('/data/reteco_v1_1'))
    ap.add_argument('--inputs', type=Path, default=Path('runs/experiments/task_1a/e04/inputs_train'))
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    inputs = args.inputs
    data, queries = load(inputs, args.scores)
    qrels = {d: read_qrels(args.data / 'track1_tempo' / d / 'qrels_train.txt') for d in DOMAINS}
    evaluator = pytrec_eval.RelevanceEvaluator({q: r for d in DOMAINS for q, r in qrels[d].items()}, METRICS)
    b = json.loads(args.summary.read_text(encoding='utf-8'))['selected']['B']
    sub = {k: v for k, v in data.items() if queries[k]['status'] == 'target'}
    base, run_b = evaluate(evaluator, sub, system='temporal', K=b['K'], w=b['w'], lam=0.0, mu=0.0)
    forced, run_f = evaluate(evaluator, sub, system='temporal', K=b['K'], w=b['w'], lam=args.lam, mu=args.mu)
    rows = []
    for (d, q), items in sub.items():
        gold = {x for x, r in qrels[d][q].items() if r > 0}
        info = {x['doc']: x for x in items}
        delta = forced[q]['ndcg_cut_10'] - base[q]['ndcg_cut_10']
        order = lambda run: [x for x, _ in sorted(run[q].items(), key=lambda kv: (kv[1], kv[0]), reverse=True)]
        top_b, top_f = order(run_b), order(run_f)
        moved = [x for x in top_f[:10] if x not in top_b[:10]]
        rows.append({'domain': d, 'query_id': q, 'title': queries[(d, q)]['title'][:160], 'delta_ndcg10': delta,
                     'targets': [(t['text'], t['relation'], t.get('reason', t.get('confidence'))) for t in queries[(d, q)]['targets']],
                     'entered_top10': [{'doc': x, 'gold': x in gold, 'relation': info[x]['rel'], 'evidence': info[x]['evidence'][:1]} for x in moved],
                     'gold_rank_b': [top_b.index(g) + 1 for g in gold if g in top_b][:5],
                     'gold_rank_forced': [top_f.index(g) + 1 for g in gold if g in top_f][:5]})
    changed = [r for r in rows if abs(r['delta_ndcg10']) > 1e-9]
    changed.sort(key=lambda r: r['delta_ndcg10'])
    entered = [e for r in rows for e in r['entered_top10']]
    summary = {'lam': args.lam, 'mu': args.mu, 'target_queries': len(rows), 'changed': len(changed),
               'wins': sum(r['delta_ndcg10'] > 0 for r in changed), 'losses': sum(r['delta_ndcg10'] < 0 for r in changed),
               'docs_entering_top10': len(entered), 'of_which_gold': sum(e['gold'] for e in entered),
               'macro_delta_target_queries': sum(r['delta_ndcg10'] for r in rows) / len(rows),
               'examples_losses': changed[:6], 'examples_wins': changed[::-1][:6]}
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print({k: v for k, v in summary.items() if not k.startswith('examples')})
    for label in ('examples_wins', 'examples_losses'):
        print('=====', label)
        for r in summary[label]:
            print(r['domain'], r['query_id'], round(r['delta_ndcg10'], 3), '|', r['title'][:90], '|', r['targets'][:2], '| gold ranks B', r['gold_rank_b'], '->', r['gold_rank_forced'])
            for e in r['entered_top10'][:2]:
                print('    entered:', 'GOLD' if e['gold'] else 'not-marked', e['relation'], (e['evidence'][0]['snippet'][:150] if e['evidence'] else ''))


if __name__ == '__main__':
    main()

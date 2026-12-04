"""E04 step 3 (CPU, local): compare Gemma, a semantic reranker and the reranker + temporal signal.

Systems (all rerank the saved EmbeddingGemma 300M 512/64 top-100; ranks beyond K keep Gemma order):
  A  gemma           saved ranking
  B  rerank          (1-w) z(reranker) + w z(gemma) over the top K       -> parameters K, w
  C  rerank+temporal B + lam*coverage if 'compatible', - lam*mu if 'incompatible', 0 if 'unknown'
                     -> parameters lam, mu (B's K, w fixed first, so C - B isolates the temporal signal)
  N  rerank+naive    B + lam*share of query years found near event terms, ignoring date roles (control)

Gold, qrels and guidance are read only to evaluate and to describe diagnostics. Train mode selects
parameters (and runs a 5-fold out-of-fold check of the selection procedure); dev mode needs the frozen
train config and refuses to run twice unless --allow-rerun is given.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean

import pytrec_eval

from experiment_1a_rrf import read_qrels, write_trec

DOMAINS = ('economics', 'history')
KS = (20, 50, 100)
WS = (0.0, 0.25, 0.5, 0.75)
LAMS = (0.0, 0.25, 0.5, 1.0, 2.0)
MUS = (0.0, 0.5, 1.0)
METRICS = {'ndcg_cut_10', 'recall_10', 'recall_100'}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def load(inputs, scores_path):
    ce = {r['pair_id']: r['score'] for r in rows(scores_path)}
    temporal = {r['pair_id']: r for r in rows(Path(inputs) / 'temporal.jsonl')}
    queries = {(r['domain'], r['query_id']): r for r in rows(Path(inputs) / 'queries.jsonl')}
    data = defaultdict(list)
    for p in rows(Path(inputs) / 'pairs.jsonl'):
        t = temporal[p['pair_id']]
        data[(p['domain'], p['query_id'])].append({
            'doc': p['doc_id'], 'rank': p['gemma_rank'], 'g': p['gemma_score'], 'ce': ce[p['pair_id']],
            'rel': t['relation'], 'cov': t['coverage'], 'naive': t['naive_year_overlap'], 'evidence': t['evidence']})
    for items in data.values():
        items.sort(key=lambda x: x['rank'])
    missing = set(ce) ^ {f"{d}|{q}|{x['doc']}" for (d, q), items in data.items() for x in items}
    if missing:
        raise ValueError(f'{len(missing)} pair ids differ between scores and inputs')
    return data, queries


def zscores(values):
    m = mean(values)
    sd = math.sqrt(mean((v - m) ** 2 for v in values))
    return [(v - m) / sd if sd > 1e-9 else 0.0 for v in values]


def rank_query(items, system, K=100, w=0.0, lam=0.0, mu=0.0):
    """Return {doc: score}; reranked top K sit above the untouched Gemma tail."""
    if system == 'gemma':
        return {x['doc']: x['g'] for x in items}
    head, tail = items[:K], items[K:]
    zc, zg = zscores([x['ce'] for x in head]), zscores([x['g'] for x in head])
    out = {}
    for x, a, b in zip(head, zc, zg):
        s = (1 - w) * a + w * b
        if system == 'temporal':
            if x['rel'] == 'compatible':
                s += lam * x['cov']
            elif x['rel'] == 'incompatible':
                s -= lam * mu
        elif system == 'naive':
            s += lam * x['naive']
        out[x['doc']] = 1000.0 + s
    for x in tail:
        out[x['doc']] = x['g']
    return out


def evaluate(evaluator, data, **cfg):
    run = {q: rank_query(items, **cfg) for (_, q), items in data.items()}
    return evaluator.evaluate(run), run


def macro(per_query, keys, metric='ndcg_cut_10'):
    """Mean of per-domain means over the selected (domain, qid) keys."""
    by = defaultdict(list)
    for domain, q in keys:
        by[domain].append(per_query[q].get(metric, 0.0))
    return mean(mean(v) for v in by.values())


def select(grid, per_cfg, keys):
    # Highest macro nDCG@10; ties prefer the earlier (simpler, lower-intervention) grid entry.
    return max(range(len(grid)), key=lambda i: (round(macro(per_cfg[i], keys), 12), -i))


def b_grid():
    return [dict(system='rerank_b', K=K, w=w) for K in KS for w in WS]


def run_b(cfg):
    return dict(system='temporal', K=cfg['K'], w=cfg['w'], lam=0.0, mu=0.0)


def selection(evaluator, data, keys):
    """Procedure under test: choose (K, w) for B, then (lam, mu) for C and lam for the control."""
    sub = {k: data[k] for k in keys}
    bg = b_grid()
    b_runs = [evaluate(evaluator, sub, **run_b(c))[0] for c in bg]
    b = bg[select(bg, b_runs, keys)]
    cg = [dict(system='temporal', K=b['K'], w=b['w'], lam=l, mu=m) for l in LAMS for m in MUS if l > 0 or m == 0]
    c_runs = [evaluate(evaluator, sub, **c)[0] for c in cg]
    c = cg[select(cg, c_runs, keys)]
    ng = [dict(system='naive', K=b['K'], w=b['w'], lam=l) for l in LAMS]
    n_runs = [evaluate(evaluator, sub, **c)[0] for c in ng]
    n = ng[select(ng, n_runs, keys)]
    return {'B': dict(b, system='temporal', lam=0.0, mu=0.0), 'C': c, 'N': n,
            'B_grid': [(dict(g), macro(r, keys)) for g, r in zip(bg, b_runs)],
            'C_grid': [(dict(g), macro(r, keys)) for g, r in zip(cg, c_runs)],
            'N_grid': [(dict(g), macro(r, keys)) for g, r in zip(ng, n_runs)]}


def cfg_of(sel, name):
    c = dict(sel[name])
    if name == 'B':
        c.update(system='temporal', lam=0.0, mu=0.0)  # lam=0 -> identical to the plain reranker interpolation
    return c


def bootstrap_diff(a, b, keys, n=2000, seed=42):
    """Paired bootstrap of the macro-over-domains mean nDCG@10 difference (a - b)."""
    rng = random.Random(seed)
    by = defaultdict(list)
    for d, q in keys:
        by[d].append(a[q]['ndcg_cut_10'] - b[q]['ndcg_cut_10'])
    stats = []
    for _ in range(n):
        stats.append(mean(mean(rng.choices(v, k=len(v))) for v in by.values()))
    stats.sort()
    return mean(mean(v) for v in by.values()), stats[int(.025 * n)], stats[int(.975 * n) - 1]


def summarise(per_cfg, keys):
    out = {}
    for domain in DOMAINS:
        ks = [k for k in keys if k[0] == domain]
        out[domain] = {'queries': len(ks), **{m: mean(per_cfg[q].get(m, 0.0) for _, q in ks) for m in sorted(METRICS)}}
    out['macro'] = {m: mean(out[d][m] for d in DOMAINS) for m in sorted(METRICS)}
    return out


def diagnostics(qrels, data, queries):
    """Group each query by Gemma's ranking (diagnostic only) and by parser status."""
    groups = {}
    for (domain, q), items in data.items():
        gold = {d for d, r in qrels[domain][q].items() if r > 0}
        ranks = {x['doc']: x['rank'] for x in items}
        hit10 = any(ranks.get(d, 999) <= 10 for d in gold)
        hit100 = any(d in ranks for d in gold)
        groups[(domain, q)] = ('hit_top10' if hit10 else 'miss_top10' if hit100 else 'miss_top100',
                               queries[(domain, q)]['status'])
    return groups


def by_subset(per_systems, groups, which):
    out = {}
    for label in sorted({g[which] for g in groups.values()}):
        keys = [k for k, g in groups.items() if g[which] == label]
        out[label] = {'queries': len(keys)}
        for name, pq in per_systems.items():
            out[label][name] = {m: mean(pq[q].get(m, 0.0) for _, q in keys) for m in ('ndcg_cut_10', 'recall_10')}
    return out


def examples(per_systems, runs, data, queries, qrels, a, b, limit=6):
    """Largest wins/losses of system `a` over `b` among queries where they differ, with evidence."""
    diffs = []
    for key, items in data.items():
        d, q = key
        delta = per_systems[a][q]['ndcg_cut_10'] - per_systems[b][q]['ndcg_cut_10']
        if abs(delta) > 1e-9:
            diffs.append((delta, key))
    diffs.sort()
    picks = {'losses': diffs[:limit], 'wins': diffs[::-1][:limit]}
    out = {}
    for label, chosen in picks.items():
        out[label] = []
        for delta, (d, q) in chosen:
            gold = {x for x, r in qrels[d][q].items() if r > 0}
            info = {x['doc']: x for x in data[(d, q)]}

            def top(run):
                return [x for x, _ in sorted(run[q].items(), key=lambda kv: (kv[1], kv[0]), reverse=True)[:10]]
            pr = queries[(d, q)]
            out[label].append({
                'domain': d, 'query_id': q, 'delta_ndcg10': delta, 'title': pr['title'], 'event_text': pr['event_text'][:300],
                'status': pr['status'],
                'target_dates': [{'text': t['text'], 'relation': t['relation'], 'reason': t.get('reason', t.get('confidence'))} for t in pr['targets']],
                'gold_ranks_gemma': sorted(info[g]['rank'] for g in gold if g in info),
                'top10_b': [(x, x in gold, info[x]['rel']) for x in top(runs[b])],
                'top10_a': [(x, x in gold, info[x]['rel']) for x in top(runs[a])],
                'evidence_in_top1_of_a': info[top(runs[a])[0]]['evidence'][:2]})
    return out


def report_md(result, split):
    L = [f'# E04: Gemma, reranker semántico y señal temporal ({split})', '']
    L.append(f"Reranker `{result['reranker']}`; candidatos: top 100 de EmbeddingGemma 300M 512/64. Parámetros por sistema: B (K, w) = "
             f"{result['selected']['B']['K']}, {result['selected']['B']['w']}; C (lam, mu) = {result['selected']['C']['lam']}, {result['selected']['C']['mu']}; "
             f"control N lam = {result['selected']['N']['lam']}.")
    L += ['', '| Sistema | Macro nDCG@10 | Macro Recall@10 | Economics nDCG@10 | History nDCG@10 |', '| --- | ---: | ---: | ---: | ---: |']
    for name, label in (('A', 'A Gemma solo'), ('R', 'Reranker solo (w=0, K=100)'), ('B', 'B reranker + Gemma'), ('C', 'C B + señal temporal con roles'), ('N', 'N B + años sin roles (control)')):
        s = result['metrics'][name]
        L.append(f"| {label} | {s['macro']['ndcg_cut_10']:.4f} | {s['macro']['recall_10']:.4f} | {s['economics']['ndcg_cut_10']:.4f} | {s['history']['ndcg_cut_10']:.4f} |")
    L += ['', '## Diferencias pareadas (macro nDCG@10, intervalo bootstrap 95 %)', '', '| Comparación | Δ | IC 95 % |', '| --- | ---: | --- |']
    for k, (m, lo, hi) in result['paired'].items():
        L.append(f'| {k} | {m:+.4f} | [{lo:+.4f}, {hi:+.4f}] |')
    if 'cross_validation' in result:
        cv = result['cross_validation']
        L += ['', f"## Validación cruzada de 5 particiones ({cv['note']})", '', '| Sistema | nDCG@10 fuera de muestra |', '| --- | ---: |']
        for k, v in cv['macro_ndcg_cut_10'].items():
            L.append(f'| {k} | {v:.4f} |')
    for title, key in (('Por grupo de Gemma (diagnóstico)', 'by_group'), ('Por estado del analizador temporal', 'by_status')):
        L += ['', f'## {title}', '', '| Subconjunto | Consultas | A | B | C | N |', '| --- | ---: | ---: | ---: | ---: | ---: |']
        for label, s in result[key].items():
            L.append(f"| {label} | {s['queries']} | " + ' | '.join(f"{s[n]['ndcg_cut_10']:.4f}" for n in ('A', 'B', 'C', 'N')) + ' |')
    w = result['win_loss']
    L += ['', '## Consultas que ganan y pierden (nDCG@10)', '', '| Comparación | Ganan | Pierden | Empatan |', '| --- | ---: | ---: | ---: |']
    for k, v in w.items():
        L.append(f"| {k} | {v['wins']} | {v['losses']} | {v['ties']} |")
    L += ['', '## Relación temporal en los candidatos (solo consultas con fecha objetivo)', '', '| Relación | Pares | Gold | % gold |', '| --- | ---: | ---: | ---: |']
    for rel, s in result['relation_vs_gold'].items():
        L.append(f"| {rel} | {s['pairs']} | {s['gold']} | {100 * s['gold'] / max(1, s['pairs']):.1f} |")
    L += ['', result['limitations']]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--split', choices=('train', 'dev'), required=True)
    ap.add_argument('--scores', type=Path, required=True, help='scores.jsonl from the GPU job')
    ap.add_argument('--inputs', type=Path, help='default runs/experiments/task_1a/e04/inputs_<split>')
    ap.add_argument('--frozen', type=Path, help='train summary.json whose selected config is applied (dev only)')
    ap.add_argument('--data', type=Path, default=Path('/data/reteco_v1_1'))
    ap.add_argument('--out', type=Path, default=Path('runs/experiments/task_1a/e04'))
    ap.add_argument('--allow-rerun', action='store_true')
    args = ap.parse_args()
    inputs = args.inputs or args.out / f'inputs_{args.split}'
    if args.split == 'dev':
        if not args.frozen:
            raise SystemExit('dev needs --frozen <train summary.json>')
        lock = args.out / 'dev_evaluated.lock'
        if lock.exists() and not args.allow_rerun:
            raise SystemExit(f'Dev was already evaluated ({lock}); pass --allow-rerun only with a documented reason')
    data, queries = load(inputs, args.scores)
    qrels = {d: read_qrels(args.data / 'track1_tempo' / d / f'qrels_{args.split}.txt') for d in DOMAINS}
    flat_qrels = {q: r for d in DOMAINS for q, r in qrels[d].items()}
    if len(flat_qrels) != sum(len(v) for v in qrels.values()) or {q for _, q in data} != set(flat_qrels):
        raise ValueError('Query IDs differ between inputs and qrels (or collide across domains)')
    evaluator = pytrec_eval.RelevanceEvaluator(flat_qrels, METRICS)
    keys = sorted(data)
    result = {'created_utc': datetime.now(timezone.utc).isoformat(), 'split': args.split, 'reranker': 'BAAI/bge-reranker-v2-m3@953dc6f6',
              'candidate_depth': 100, 'inputs': {'scores.jsonl': sha(args.scores), **{n: sha(inputs / n) for n in ('pairs.jsonl', 'temporal.jsonl', 'queries.jsonl')}}}
    if args.split == 'train':
        sel = selection(evaluator, data, keys)
        result['selected_by'] = 'macro nDCG@10 over Economics and History in train; ties favour the earlier grid entry (less intervention)'
        # Out-of-fold check of the selection procedure itself.
        rng = random.Random(42)
        folds = {k: i % 5 for i, k in enumerate(sorted(keys, key=lambda _: rng.random()))}
        oof = {name: {} for name in 'ABCNR'}
        for f in range(5):
            tr, te = [k for k in keys if folds[k] != f], [k for k in keys if folds[k] == f]
            s = selection(evaluator, data, tr)
            for name, cfg in (('A', dict(system='gemma')), ('R', dict(system='temporal', K=100, w=0.0, lam=0.0, mu=0.0)),
                              ('B', cfg_of(s, 'B')), ('C', s['C']), ('N', s['N'])):
                pq, _ = evaluate(evaluator, {k: data[k] for k in te}, **cfg)
                oof[name].update(pq)
        result['cross_validation'] = {'note': 'parámetros elegidos en 4/5 de train y evaluados en el 1/5 restante',
                                      'macro_ndcg_cut_10': {n: macro(oof[n], keys) for n in 'ARBCN'}}
        selected = {k: sel[k] for k in ('B', 'C', 'N')}
        result['grids'] = {k: sel[k] for k in ('B_grid', 'C_grid', 'N_grid')}
    else:
        frozen = json.loads(args.frozen.read_text(encoding='utf-8'))
        selected = frozen['selected']
        result['frozen_from'] = {'path': str(args.frozen), 'sha256': sha(args.frozen)}
    result['selected'] = selected
    cfgs = {'A': dict(system='gemma'), 'R': dict(system='temporal', K=100, w=0.0, lam=0.0, mu=0.0),
            'B': cfg_of(selected, 'B'), 'C': selected['C'], 'N': selected['N']}
    per, runs = {}, {}
    for name, cfg in cfgs.items():
        per[name], runs[name] = evaluate(evaluator, data, **cfg)
    result['metrics'] = {n: summarise(per[n], keys) for n in per}
    result['paired'] = {f'{x} - {y}': bootstrap_diff(per[x], per[y], keys) for x, y in (('B', 'A'), ('C', 'A'), ('C', 'B'), ('N', 'B'), ('C', 'N'), ('R', 'A'))}
    groups = diagnostics(qrels, data, queries)
    gq = {(d, q): g for (d, q), g in groups.items()}
    result['by_group'] = by_subset(per, {k: {0: v[0], 1: v[1]} for k, v in gq.items()}, 0)
    result['by_status'] = by_subset(per, {k: {0: v[0], 1: v[1]} for k, v in gq.items()}, 1)
    result['win_loss'] = {}
    for x, y in (('B', 'A'), ('C', 'A'), ('C', 'B'), ('N', 'B')):
        deltas = [per[x][q]['ndcg_cut_10'] - per[y][q]['ndcg_cut_10'] for _, q in keys]
        result['win_loss'][f'{x} vs {y}'] = {'wins': sum(d > 1e-9 for d in deltas), 'losses': sum(d < -1e-9 for d in deltas), 'ties': sum(abs(d) <= 1e-9 for d in deltas)}
    rel = defaultdict(lambda: {'pairs': 0, 'gold': 0})
    for (d, q), items in data.items():
        if queries[(d, q)]['status'] != 'target':
            continue
        gold = {x for x, r in qrels[d][q].items() if r > 0}
        for x in items:
            rel[x['rel']]['pairs'] += 1
            rel[x['rel']]['gold'] += x['doc'] in gold
    result['relation_vs_gold'] = dict(rel)
    result['parser_status'] = dict(Counter(queries[k]['status'] for k in keys))
    result['limitations'] = ('Analizador de reglas (título + frases con «?»), no LLM; las relaciones temporales dependen de ventanas léxicas de ±110 caracteres con al menos 2 términos del evento. '
                             'Los candidatos no marcados no son negativos verdaderos. Solo dos dominios (Economics, History); no es el promedio de 13 dominios. '
                             + ('Los parámetros se eligieron en estas mismas consultas; la validación cruzada es la estimación fuera de muestra. ' if args.split == 'train' else 'Dev ya se había consultado en experimentos anteriores; esta es una única pasada con la configuración congelada. ')
                             + 'Un reranker que solo permuta el top 100 no mejora el Recall@100.')
    ex = {'C_vs_B': examples(per, runs, data, queries, qrels, 'C', 'B'), 'B_vs_A': examples(per, runs, data, queries, qrels, 'B', 'A')}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    out = args.out / 'runs' / f'e04-{args.split}-{stamp}'
    out.mkdir(parents=True, exist_ok=False)
    for name in per:
        for domain in DOMAINS:
            write_trec(out / f'{domain}_{args.split}_{name}.trec', {q: run for (d, q), run in ((k, runs[name][k[1]]) for k in keys) if d == domain})
    (out / 'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, default=list) + '\n', encoding='utf-8')
    (out / 'examples.json').write_text(json.dumps(ex, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    (out / 'report.md').write_text(report_md(result, args.split), encoding='utf-8')
    if args.split == 'dev':
        (args.out / 'dev_evaluated.lock').write_text(f'{out} {datetime.now(timezone.utc).isoformat()}\n')
    print(report_md(result, args.split))
    print('Results:', out)


if __name__ == '__main__':
    main()

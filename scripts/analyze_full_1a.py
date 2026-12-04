"""Validate and compare completed full-domain 1a experiments."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean
import pytrec_eval


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_qrels(path):
    result={}
    for line in path.read_text(encoding='utf-8').splitlines():
        q,_,doc,rel=line.split();result.setdefault(q,{})[doc]=int(rel)
    return result


def validate_ranking(path,reference):
    scores={}
    for line in path.read_text(encoding='utf-8').splitlines():
        q,_,doc,rank,score,_=line.split();score=float(score)
        if not math.isfinite(score):raise ValueError(f'Non-finite score: {path}/{q}')
        per_query=scores.setdefault(q,{})
        if doc in per_query or int(rank)!=len(per_query)+1:raise ValueError(f'Duplicate ID or invalid rank: {path}/{q}')
        per_query[doc]=score
    if set(scores)!=set(reference):raise ValueError(f'Query IDs differ from qrels: {path}')
    if any(len(v)!=100 for v in scores.values()):raise ValueError(f'Expected 100 documents per query: {path}')
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--data',type=Path,default=Path('/data/reteco_v1_1'))
    p.add_argument('--audit',type=Path,default=Path('runs/cloud/audit-1a-20261111T005222Z/summary.json'))
    p.add_argument('--out',type=Path,default=Path('runs/analysis/full_1a'))
    args=p.parse_args();expected=read_json(args.audit)['per_domain'];runs={}
    for path in args.runs:
        if (path/'exit_code.txt').read_text().strip()!='0':raise ValueError(f'Job failed: {path}')
        manifest=read_json(path/'manifest.json');domain=manifest['domain'];strategy=manifest['strategy'];key=(domain,strategy)
        if key in runs:raise ValueError(f'Duplicate run: {key}')
        stats=read_json(path/'stats.json')
        if stats['documents']!=expected[domain]['count'] or stats['empty_documents']:
            raise ValueError(f'Unexpected document coverage: {key} {stats}')
        item={'run':path.name,'manifest':manifest,'stats':stats,'metrics':{}}
        for split in ('train','dev'):
            qr=read_qrels(args.data/'track1_tempo'/domain/f'qrels_{split}.txt')
            baseline=read_json(path/f'{domain}_bm25_{split}_metrics.json')
            methods={'bm25':{'ndcg_cut_10':baseline['ndcg_cut_10'],'recall_10':baseline['recall_10']}}
            for method in ('head','windows'):
                scores=validate_ranking(path/f'{domain}_{strategy}_{split}_{method}.trec',qr)
                actual=pytrec_eval.RelevanceEvaluator(qr,{'ndcg_cut_10','recall_10'}).evaluate(scores)
                metrics=read_json(path/f'{domain}_{strategy}_{split}_{method}_metrics.json')
                if len(actual)!=len(qr) or metrics['scored_queries']!=len(qr):raise ValueError(f'Coverage differs: {key}/{split}/{method}')
                for metric in ('ndcg_cut_10','recall_10'):
                    calculated=mean(v[metric] for v in actual.values())
                    if abs(calculated-metrics[metric])>1e-6:raise ValueError(f'Metric mismatch: {key}/{split}/{method}/{metric}')
                methods[method]={'ndcg_cut_10':metrics['ndcg_cut_10'],'recall_10':metrics['recall_10'],'per_query':actual}
            item['metrics'][split]=methods
        runs[key]=item
    args.out.mkdir(parents=True,exist_ok=True)
    lines=['# Comparación de recuperación densa de 1a','','| Dominio | Estrategia | Split | Consultas | BM25 nDCG@10 | Recorte nDCG@10 | Ventanas nDCG@10 |', '| --- | --- | --- | ---: | ---: | ---: | ---: |']
    for (domain,strategy),r in sorted(runs.items()):
        for split in ('train','dev'):
            m=r['metrics'][split]; n=len(m['head']['per_query'])
            lines.append(f"| {domain} | {strategy} | {split} | {n} | {m['bm25']['ndcg_cut_10']:.4f} | {m['head']['ndcg_cut_10']:.4f} | {m['windows']['ndcg_cut_10']:.4f} |")
    lines.extend(['','Las variantes de recorte y ventanas solo difieren para las consultas que exceden 2048 tokens. Cada corrida busca en todo el corpus del dominio y conserva el máximo de similitud por documento. El valor por dominio no equivale al promedio oficial de los 13 dominios.','','## Consultas largas','','| Dominio | Split | Consulta | Estrategia | nDCG recorte | nDCG ventanas |','| --- | --- | --- | --- | ---: | ---: |'])
    for (domain,strategy),r in sorted(runs.items()):
        for item in r['manifest']['long_queries']:
            q=item['query_id'];split=item['split'];m=r['metrics'][split]
            lines.append(f"| {domain} | {split} | {q} | {strategy} | {m['head']['per_query'][q]['ndcg_cut_10']:.4f} | {m['windows']['per_query'][q]['ndcg_cut_10']:.4f} |")
    lines.extend(['','BM25 es la línea base ya medida. Los embeddings son búsqueda densa sin reordenamiento temporal. No se guardan los vectores como índice reutilizable.'])
    (args.out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (args.out/'summary.json').write_text(json.dumps({f'{d}/{s}':r for (d,s),r in runs.items()},indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'Validated {len(runs)} complete runs; wrote {args.out}/report.md')


if __name__=='__main__':main()

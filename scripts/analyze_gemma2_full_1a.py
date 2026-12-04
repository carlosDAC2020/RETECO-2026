"""Verify and compare full-domain EmbeddingGemma 2 1a runs."""
import argparse
import json
from pathlib import Path
from statistics import mean
import pytrec_eval
from analyze_full_1a import read_qrels, validate_ranking
from experiment_1a_rrf import FULL, PILOT, RUNS


def read_json(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--data',type=Path,default=Path('/data/reteco_v1_1'))
    p.add_argument('--audit',type=Path,default=Path('runs/cloud/audit-1a-20261111T005222Z/summary.json'))
    p.add_argument('--out',type=Path,default=Path('runs/analysis/gemma2_full_1a'))
    args=p.parse_args();expected=read_json(args.audit)['per_domain'];runs={}
    for path in args.runs:
        if (path/'exit_code.txt').read_text().strip()!='0':raise ValueError(f'Job failed: {path}')
        manifest=read_json(path/'manifest.json');domain=manifest['domain'];stats=read_json(path/'stats.json')
        if domain in runs or manifest['model']!='google/embeddinggemma-2':raise ValueError(f'Unexpected or duplicate run {path}')
        if stats['documents']!=expected[domain]['count'] or stats['empty_documents']:raise ValueError(f'Incomplete corpus: {domain}')
        result={'run':path.name,'manifest':manifest,'stats':stats,'metrics':{}}
        for split in ('train','dev'):
            qr=read_qrels(args.data/'track1_tempo'/domain/f'qrels_{split}.txt')
            old=(PILOT/'iota'/f'512_64_{split}_metrics.json') if domain=='iota' else (FULL/RUNS[(domain,'512_64')]/f'{domain}_512_64_{split}_head_metrics.json')
            old_metrics=read_json(old);baseline=read_json(path/f'{domain}_bm25_{split}_metrics.json')
            methods={'bm25':{'ndcg_cut_10':baseline['ndcg_cut_10'],'recall_10':baseline['recall_10']},'gemma300m':{'ndcg_cut_10':old_metrics['ndcg_cut_10'],'recall_10':old_metrics['recall_10']}}
            for method in ('head','full'):
                ranking=validate_ranking(path/f'{domain}_gemma2_512_64_{split}_{method}.trec',qr)
                actual=pytrec_eval.RelevanceEvaluator(qr,{'ndcg_cut_10','recall_10'}).evaluate(ranking)
                saved=read_json(path/f'{domain}_gemma2_512_64_{split}_{method}_metrics.json')
                if len(actual)!=len(qr) or saved['scored_queries']!=len(qr):raise ValueError(f'Query coverage: {domain}/{split}/{method}')
                for metric in ('ndcg_cut_10','recall_10'):
                    if abs(mean(x[metric] for x in actual.values())-saved[metric])>1e-6:raise ValueError(f'Metric mismatch: {domain}/{split}/{method}/{metric}')
                methods[method]={'ndcg_cut_10':saved['ndcg_cut_10'],'recall_10':saved['recall_10'],'per_query':actual}
            result['metrics'][split]=methods
        runs[domain]=result
    args.out.mkdir(parents=True,exist_ok=True)
    lines=['# Comparación de EmbeddingGemma 2 para 1a','','| Dominio | Split | Consultas | BM25 | Gemma 300M 512 | Gemma 2 recorte | Gemma 2 completa |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for domain,r in sorted(runs.items()):
        for split in ('train','dev'):
            m=r['metrics'][split]
            lines.append(f"| {domain} | {split} | {len(m['head']['per_query'])} | {m['bm25']['ndcg_cut_10']:.4f} | {m['gemma300m']['ndcg_cut_10']:.4f} | {m['head']['ndcg_cut_10']:.4f} | {m['full']['ndcg_cut_10']:.4f} |")
    lines+=['','Valores nDCG@10 por dominio; no son el promedio oficial entre 13 dominios. Gemma 300M y Gemma 2 usan cortes de 512 tokens y solapamiento de 64 según sus propios tokenizadores: los límites de texto pueden diferir. Gemma 2 usa la consulta completa hasta 8192 tokens; el recorte usa 1900 tokens de su tokenizador. El Gemma 300M de referencia recorta consultas largas con su propio tokenizador. Dev ya se inspeccionó en experimentos anteriores.','','## Consultas largas','','| Dominio | Split | ID | Gemma 2 recorte | Gemma 2 completa |','| --- | --- | --- | ---: | ---: |']
    for domain,r in sorted(runs.items()):
        for q in r['manifest']['long_queries']:
            m=r['metrics'][q['split']];qid=q['query_id']
            lines.append(f"| {domain} | {q['split']} | {qid} | {m['head']['per_query'][qid]['ndcg_cut_10']:.4f} | {m['full']['per_query'][qid]['ndcg_cut_10']:.4f} |")
    (args.out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (args.out/'summary.json').write_text(json.dumps(runs,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(f'Validated {len(runs)} runs; wrote {args.out}/report.md')


if __name__=='__main__':main()

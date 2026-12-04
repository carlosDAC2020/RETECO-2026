"""Fuse existing 1a BM25 and dense rankings with fixed unweighted RRF."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
import pytrec_eval

BASE=Path('runs/cloud/bm25-full-20261110T010737Z/baseline/track1_tempo')
PILOT=Path('runs/cloud_embedding_pilot_1a/embedding-1a-20261111T015431Z')
FULL=Path('runs/cloud_full_1a')
RUNS={
    ('economics','512_64'):'full-1a-economics-512_64-20261111T025042Z',
    ('economics','1024_128'):'full-1a-economics-1024_128-20261111T025549Z',
    ('history','512_64'):'full-1a-history-512_64-20261111T025606Z',
    ('history','1024_128'):'full-1a-history-1024_128-20261111T025635Z',
}

def read_trec(path):
    out=defaultdict(list);seen=defaultdict(set)
    with path.open(encoding='utf-8') as f:
        for line in f:
            q,_,doc,rank,score,_=line.split();rank=int(rank);score=float(score)
            if not math.isfinite(score) or rank!=len(out[q])+1 or doc in seen[q]:raise ValueError(f'Invalid ranking in {path}/{q}')
            out[q].append((doc,score));seen[q].add(doc)
    if any(len(rows)!=100 for rows in out.values()):raise ValueError(f'Expected 100 entries per query: {path}')
    return dict(out)

def read_qrels(path):
    out=defaultdict(dict)
    with path.open(encoding='utf-8') as f:
        for line in f:
            q,_,d,r=line.split();out[q][d]=int(r)
    return dict(out)

def fuse(bm25,dense,k=60):
    if set(bm25)!=set(dense):raise ValueError('Query IDs do not match')
    out={}
    for q in bm25:
        scores=defaultdict(float)
        for ranking in (bm25[q],dense[q]):
            for rank,(doc,_) in enumerate(ranking,1):scores[doc]+=1/(k+rank)
        out[q]=dict(scores)
    return out

def measure(qrels,scores):
    if set(qrels)!=set(scores):raise ValueError('Query IDs differ from qrels')
    result=pytrec_eval.RelevanceEvaluator(qrels,{'ndcg_cut_10','recall_10','recall_100'}).evaluate(scores)
    if len(result)!=len(qrels):raise ValueError('Missing metric results')
    return {'queries':len(result),**{metric:mean(x[metric] for x in result.values()) for metric in ('ndcg_cut_10','recall_10','recall_100')},'per_query':result}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write_trec(path, rankings):
    with path.open('w',encoding='utf-8',newline='\n') as f:
        for q,docs in rankings.items():
            # trec_eval breaks equal scores by descending document ID.
            for rank,(doc,score) in enumerate(sorted(docs.items(),key=lambda x:(x[1],x[0]),reverse=True)[:100],1):
                f.write(f'{q} Q0 {doc} {rank} {score:.16g} rrf60\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('/data/reteco_v1_1'))
    parser.add_argument('--out',type=Path,default=Path('runs/experiments/task_1a'))
    args=parser.parse_args()
    name='rrf60-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out=args.out/'runs'/name;out.mkdir(parents=True,exist_ok=False)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'method':'RRF','k':60,'weights':{'bm25':1,'embedding':1},'input_cutoff':100,'output_cutoff':100,'domains':['iota','economics','history'],'splits':['train','dev'],'dataset':'v1.1','no_parameter_tuning':True,'queries_long_policy':'head and windows; IOTA has no long queries','inputs':{},'results':{}}
    for domain in result['domains']:
        for strategy in ('512_64','1024_128'):
            directory=PILOT if domain=='iota' else FULL/RUNS[(domain,strategy)]
            if (directory/'exit_code.txt').read_text().strip()!='0':raise ValueError(f'Incomplete run {directory}')
            for split in result['splits']:
                bpath=BASE/domain/f'run_1a_{split}.trec'
                bm25=read_trec(bpath);qrels=read_qrels(args.data/'track1_tempo'/domain/f'qrels_{split}.txt')
                variants=('head',) if domain=='iota' else ('head','windows')
                for variant in variants:
                    dpath=(directory/'iota'/f'{strategy}_{split}.trec') if domain=='iota' else (directory/f'{domain}_{strategy}_{split}_{variant}.trec')
                    dense=read_trec(dpath);combined=fuse(bm25,dense)
                    query_scores={'bm25':{q:dict(rows) for q,rows in bm25.items()},'dense':{q:dict(rows) for q,rows in dense.items()},'rrf':combined}
                    metrics={label:measure(qrels,scores) for label,scores in query_scores.items()}
                    label=f'{domain}/{strategy}/{split}/{variant}';result['results'][label]=metrics
                    result['inputs'][label]={'bm25':str(bpath),'bm25_sha256':digest(bpath),'dense':str(dpath),'dense_sha256':digest(dpath)}
                    write_trec(out/f'{domain}_{strategy}_{split}_{variant}.trec',combined)
    (out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Experimento 1a: fusión BM25 + EmbeddingGemma','','RRF con k=60, pesos iguales y 100 candidatos por recuperador; sin ajuste de parámetros. Evaluación por dominio; no es media oficial de los 13 dominios.','','| Dominio | Fragmento | Split | Consulta larga | Consultas | BM25 nDCG@10 | Gemma nDCG@10 | Fusión nDCG@10 |','| --- | --- | --- | --- | ---: | ---: | ---: | ---: |']
    for key,metrics in result['results'].items():
        domain,strategy,split,variant=key.split('/')
        lines.append(f"| {domain} | {strategy} | {split} | {variant} | {metrics['rrf']['queries']} | {metrics['bm25']['ndcg_cut_10']:.4f} | {metrics['dense']['ndcg_cut_10']:.4f} | {metrics['rrf']['ndcg_cut_10']:.4f} |")
    lines.extend(['','`head` y `windows` solo difieren para consultas que exceden 2048 tokens. Los resultados provienen de rankings top 100 ya existentes; documentos fuera de ambos rankings no pueden entrar en la fusión. Las variantes de consulta larga pueden usar la misma consulta BM25 completa con distintas representaciones densas. Las diferencias de dev no se utilizaron para ajustar k ni los pesos.','','`summary.json` incluye Recall@10, Recall@100 y métricas por consulta. Los rankings TREC contienen el top 100 de la unión fusionada.'])
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Results:',out)

if __name__=='__main__':main()

"""Select one BM25 RRF weight on train, then evaluate that choice on dev."""
import argparse
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from experiment_1a_rrf import BASE, FULL, PILOT, RUNS, measure, read_qrels, read_trec, write_trec

DOMAINS=('iota','economics','history')
STRATEGIES=('512_64','1024_128')
WEIGHTS=(0.0,0.05,0.1,0.2,0.35,0.5,1.0)

def fuse(bm25,dense,weight,k=60):
    if set(bm25)!=set(dense):raise ValueError('Query IDs do not match')
    if not 0<=weight<=1:raise ValueError('weight out of range')
    result={}
    for query in bm25:
        scores=defaultdict(float)
        for ranking,scale in ((bm25[query],weight),(dense[query],1-weight)):
            if not scale:continue
            for rank,(doc,_) in enumerate(ranking,1):scores[doc]+=scale/(k+rank)
        result[query]=dict(scores)
    return result

def source(domain,strategy,split):
    baseline=BASE/domain/f'run_1a_{split}.trec'
    if domain=='iota':
        run=PILOT;dense=run/'iota'/f'{strategy}_{split}.trec'
    else:
        run=FULL/RUNS[(domain,strategy)];dense=run/f'{domain}_{strategy}_{split}_head.trec'
    if (run/'exit_code.txt').read_text().strip()!='0':raise ValueError(f'Incomplete run {run}')
    return baseline,dense

def load_inputs(data,split,strategy):
    inputs={}
    for domain in DOMAINS:
        bp,dp=source(domain,strategy,split)
        qpath=data/'track1_tempo'/domain/f'qrels_{split}.txt'
        inputs[domain]={'baseline':read_trec(bp),'dense':read_trec(dp),'qrels':read_qrels(qpath),
          'paths':{'bm25':str(bp),'dense':str(dp),'qrels':str(qpath)},
          'sha256':{p:hashlib.sha256(path.read_bytes()).hexdigest() for p,path in [('bm25',bp),('dense',dp),('qrels',qpath)]}}
    return inputs

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('/data/reteco_v1_1'))
    parser.add_argument('--out',type=Path,default=Path('runs/experiments/task_1a'))
    args=parser.parse_args()
    out=args.out/'runs'/('weighted-rrf60-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    out.mkdir(parents=True,exist_ok=False)
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'method':'weighted_rrf','k':60,'weights_bm25':WEIGHTS,'embedding_weight':'1 - bm25 weight','candidate_depth':100,'selected_on':'train macro mean over iota/economics/history, equally weighted','tie_break':'smallest BM25 weight','query_policy':'head for long queries','domains':DOMAINS,'dataset':'v1.1','strategies':{}}
    for strategy in STRATEGIES:
        train=load_inputs(args.data,'train',strategy);trials=[]
        for weight in WEIGHTS:
            domains={}
            for domain,x in train.items():
                metrics=measure(x['qrels'],fuse(x['baseline'],x['dense'],weight))
                domains[domain]={key:metrics[key] for key in ('queries','ndcg_cut_10','recall_10','recall_100')}
            trials.append({'bm25_weight':weight,'embedding_weight':1-weight,'macro_ndcg_cut_10':mean(v['ndcg_cut_10'] for v in domains.values()),'per_domain':domains})
        best=max(trials,key=lambda x:(x['macro_ndcg_cut_10'],-x['bm25_weight']))
        chosen=best['bm25_weight'];dev=load_inputs(args.data,'dev',strategy);evaluation={}
        for domain,x in dev.items():
            fused=fuse(x['baseline'],x['dense'],chosen)
            systems={'bm25':{q:dict(rows) for q,rows in x['baseline'].items()},'dense':{q:dict(rows) for q,rows in x['dense'].items()},'chosen':fused}
            evaluation[domain]={name:measure(x['qrels'],scores) for name,scores in systems.items()}
            write_trec(out/f'{domain}_{strategy}_dev_selected.trec',fused)
        result['strategies'][strategy]={'selected_bm25_weight':chosen,'selected_embedding_weight':1-chosen,'train_trials':trials,'dev':evaluation,'inputs':{'train':{d:{'paths':x['paths'],'sha256':x['sha256']} for d,x in train.items()},'dev':{d:{'paths':x['paths'],'sha256':x['sha256']} for d,x in dev.items()}}}
    (out/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines=['# Experimento 1a: fusión RRF ponderada','','Se eligió un peso de BM25 por tamaño de fragmento usando únicamente la media de nDCG@10 de train en tres dominios; Gemma recibe el peso restante. k=60, top 100 por sistema. Dev se evaluó solo con el peso elegido y las referencias BM25 y Gemma.','','| Fragmento | Peso BM25 elegido | Peso Gemma | Train macro nDCG@10 |','| --- | ---: | ---: | ---: |']
    for strategy,s in result['strategies'].items():
        score=next(x['macro_ndcg_cut_10'] for x in s['train_trials'] if x['bm25_weight']==s['selected_bm25_weight'])
        lines.append(f"| {strategy} | {s['selected_bm25_weight']:.2f} | {s['selected_embedding_weight']:.2f} | {score:.4f} |")
    lines+=['','| Dominio · dev | Fragmento | Consultas | BM25 nDCG@10 | Gemma nDCG@10 | Seleccionado nDCG@10 |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for strategy,s in result['strategies'].items():
        for domain,x in s['dev'].items():
            lines.append(f"| {domain} | {strategy} | {x['chosen']['queries']} | {x['bm25']['ndcg_cut_10']:.4f} | {x['dense']['ndcg_cut_10']:.4f} | {x['chosen']['ndcg_cut_10']:.4f} |")
    lines+=['','IOTA dev tiene solo 3 consultas. La selección usa tres de 13 dominios y dev ya se consultó en experimentos previos. Las consultas largas usan el recorte inicial: no se comparan aquí con ventanas. Los resultados no son el promedio oficial de 13 dominios.','', 'El peso cero conserva el orden del ranking denso: si es elegido, el resultado seleccionado es Gemma solo. Los parámetros, hashes y métricas por consulta están en `summary.json`.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Results:',out)

if __name__=='__main__':main()

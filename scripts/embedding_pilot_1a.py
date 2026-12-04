"""IOTA dense retrieval and bounded long-document/long-query diagnostics."""
import json
import os
from itertools import islice
from collections import defaultdict
from pathlib import Path
from time import monotonic
import numpy as np
import pytrec_eval
import torch
from sentence_transformers import SentenceTransformer
from task_1a_chunking import chunk_document

MODEL='google/embeddinggemma-300m'
REV='57c266a740f537b4dc058e1b0cda161fd15afa75'
DP='title: none | text: '
QP='task: search result | query: '
SIZES={'512_64':(512,64),'1024_128':(1024,128)}
DATA=Path('/data/reteco_v1_1/track1_tempo')
INPUT=Path('/inputs')
OUT=Path('/output')/os.environ['RETECO_RUN_LABEL']
OUT.mkdir(parents=True,exist_ok=True)

def load_jsonl(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)

def qrels(path):
    ret=defaultdict(dict)
    with path.open(encoding='utf-8') as f:
        for line in f:
            q,_,doc,rel=line.split();ret[q][doc]=int(rel)
    return dict(ret)

def trec(path):
    result=defaultdict(list)
    with path.open(encoding='utf-8') as f:
        for line in f:
            q,_,doc,rank,score,_=line.split();result[q].append((int(rank),doc,float(score)))
    return {q:sorted(rows) for q,rows in result.items()}

def evaluate(qr, scores):
    judged={q:qr[q] for q in scores if q in qr}
    result=pytrec_eval.RelevanceEvaluator(judged,{'ndcg_cut_10','recall_10'}).evaluate(scores)
    return {'queries':len(scores),'scored_queries':len(result),'ndcg_cut_10':sum(r['ndcg_cut_10'] for r in result.values())/len(result) if result else None,
            'recall_10':sum(r['recall_10'] for r in result.values())/len(result) if result else None,'per_query':result}

def save(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def write_trec(path, scores):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8') as f:
        for q,docs in scores.items():
            for rank,(doc,score) in enumerate(sorted(docs.items(),key=lambda x:(-x[1],x[0]))[:100],1):
                f.write(f'{q} Q0 {doc} {rank} {score:.9f} embeddinggemma\n')

def vec_queries(model, texts):
    arr=np.asarray(model.encode_query(texts,batch_size=4,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
    if not np.isfinite(arr).all() or arr.shape[1]!=768: raise ValueError('Invalid query vectors')
    return arr

def score_docs(model, docs, query_vectors, window, overlap, max_chunks=None):
    tok=model.tokenizer; result={};counts={'documents':0,'chunks_encoded':0,'documents_sampled':0,'empty_documents':0};started=monotonic()
    for doc in docs:
        best=np.full(len(query_vectors),-np.inf,dtype=np.float32)
        fragments=chunk_document(doc['id'],doc['content'],tok,DP,window,overlap)
        # Edge pools cap work; metadata makes this sampling explicit.
        if max_chunks is not None:
            selected=list(islice(fragments,max_chunks+1))
            if len(selected)>max_chunks:counts['documents_sampled']+=1
            fragments=iter(selected[:max_chunks])
        batch=[];n=0
        def flush():
            nonlocal best,n
            if not batch:return
            encoded=np.asarray(model.encode_document(batch,batch_size=8,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
            if not np.isfinite(encoded).all() or encoded.shape[1]!=768:raise ValueError('Invalid document vectors')
            best=np.maximum(best,(query_vectors@encoded.T).max(axis=1));n+=len(batch);batch.clear()
        for fragment in fragments:
            batch.append(fragment['content'])
            if len(batch)==8:flush()
        flush();counts['documents']+=1;counts['chunks_encoded']+=n
        if n:result[doc['id']]=best.tolist()
        else:counts['empty_documents']+=1
        if counts['documents']%250==0:print(f"processed {counts['documents']} docs {counts['chunks_encoded']} chunks",flush=True)
    counts['elapsed_seconds']=round(monotonic()-started,2)
    return result,counts

def sampled_extreme(model, doc, window, overlap):
    offsets=model.tokenizer(doc['content'],add_special_tokens=False,return_offsets_mapping=True,truncation=False,verbose=False)['offset_mapping']
    n=len(offsets);step=window-overlap
    total=1 if n<=window else 1+(n-window+step-1)//step
    indices=sorted(set([0,total//2,total-1]));fragments=[]
    for index in indices:
        start=index*step;end=min(start+window,n)
        a=0 if start==0 else offsets[start][0];b=len(doc['content']) if end==n else offsets[end][0]
        text=doc['content'][a:b]
        tokens=len(model.tokenizer(DP+text,add_special_tokens=True,truncation=False,verbose=False)['input_ids'])
        if tokens>2048:raise ValueError('Extreme sample exceeds model limit')
        fragments.append({'chunk_index':index,'char_start':a,'char_end':b,'input_tokens':tokens,'text':text})
    vec=np.asarray(model.encode_document([x['text'] for x in fragments],batch_size=3,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
    if vec.shape!=(len(fragments),768) or not np.isfinite(vec).all():raise ValueError('Extreme vectors invalid')
    for x in fragments:del x['text']
    return {'total_possible_chunks':total,'sampled_chunks':fragments,'vectors_finite':True,'vector_dimension':768}

def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    manifest={'model':MODEL,'revision':REV,'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','dataset':'DataScience-UIBK/RETECO-SemEval2027@v1.1','strategies':SIZES,'query_handling':'windows and head, max score across windows','iota':'full corpus and both splits','long_query_diagnostic':'BM25 top 10 per query, first 24 chunks per candidate; not full domain retrieval','extreme_document':'three sampled chunks, not full document embedding','embedding_persisted':False}
    save(OUT/'manifest.json',manifest)
    print('Loading model',flush=True)
    model=SentenceTransformer(MODEL,revision=REV,device='cuda',model_kwargs={'torch_dtype':torch.bfloat16})
    queries={split:list(load_jsonl(DATA/'iota'/f'examples_{split}.jsonl')) for split in ('train','dev')}
    combined=[(split,r) for split,rows in queries.items() for r in rows]
    qv=vec_queries(model,[r['query'] for _,r in combined])
    for key,(window,overlap) in SIZES.items():
        print(f'IOTA {key}',flush=True)
        scores,counts=score_docs(model,load_jsonl(DATA/'iota'/'documents.jsonl'),qv,window,overlap)
        for split in ('train','dev'):
            by_query={r['id']:{doc:float(values[i]) for doc,values in scores.items()} for i,(s,r) in enumerate(combined) if s==split}
            qr=qrels(DATA/'iota'/f'qrels_{split}.txt')
            write_trec(OUT/'iota'/f'{key}_{split}.trec',by_query)
            save(OUT/'iota'/f'{key}_{split}_metrics.json',evaluate(qr,by_query))
            bm25=trec(INPUT/'iota'/f'run_1a_{split}.trec')
            save(OUT/'iota'/f'bm25_{split}_metrics.json',evaluate(qr,{qid:{doc:score for _,doc,score in rows} for qid,rows in bm25.items()}))
        save(OUT/'iota'/f'{key}_stats.json',counts)
    long_queries=list(load_jsonl(INPUT/'long_query_review.jsonl'))
    edges=[]
    for row in long_queries:
        domain,split,qid=row['domain'],row['split'],row['query_id']
        rankings=trec(INPUT/domain/f'run_1a_{split}.trec')
        if qid not in rankings:raise ValueError(f'Missing BM25 ranking for {domain}/{qid}')
        candidate_ids=[doc for _,doc,_ in rankings[qid][:10]];wanted=set(candidate_ids)
        docs=[doc for doc in load_jsonl(DATA/domain/'documents.jsonl') if doc['id'] in wanted]
        if len(docs)!=len(wanted):raise ValueError(f'Missing candidates for {domain}/{qid}')
        vectors=vec_queries(model,[row['truncate_first_1900']['content']]+[x['content'] for x in row['windows_1024_128']])
        gold=qrels(DATA/domain/f'qrels_{split}.txt').get(qid,{})
        entry={'domain':domain,'split':split,'query_id':qid,'original_tokens':row['original_input_tokens'],'bm25_candidates':candidate_ids,'bm25_top10_gold_hits':len(set(candidate_ids)&{d for d,r in gold.items() if r>0}),'query_windows':len(vectors)-1,'runs':{}}
        for key,(w,o) in SIZES.items():
            matrix,stats=score_docs(model,docs,vectors,w,o,max_chunks=24)
            by_method={'head':{d:v[0] for d,v in matrix.items()},'windows':{d:max(v[1:]) for d,v in matrix.items()}}
            entry['runs'][key]={m:{'ranking':sorted(s,key=lambda x:(-s[x],x)), 'metrics':evaluate({qid:gold},{qid:s})} for m,s in by_method.items()}
            entry['runs'][key]['stats']=stats
        edges.append(entry);save(OUT/'edge'/'long_queries.json',edges)
        print(f'Edge query {domain}/{qid} completed',flush=True)
    target='bitcoin/113938_43fd3709cb82d9aa_1.txt'
    extreme=next((doc for doc in load_jsonl(DATA/'bitcoin'/'documents.jsonl') if doc['id']==target),None)
    if extreme is None:raise ValueError('Extreme document not found')
    extreme_report={'domain':'bitcoin','doc_id':target,'sampling':'first, middle, last only','strategies':{}}
    for key,(w,o) in SIZES.items():extreme_report['strategies'][key]=sampled_extreme(model,extreme,w,o)
    save(OUT/'edge'/'extreme_document.json',extreme_report)
    print('Completed all retrieval and edge cases',flush=True)

if __name__=='__main__':main()

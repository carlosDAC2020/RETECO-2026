"""Full-domain dense retrieval with bounded top-k memory and long-query variants."""
import json
import os
from pathlib import Path
import torch
from sentence_transformers import SentenceTransformer
from task_1a_chunking import chunk_document
from task_1a_batched import rank_docs_batched
from embedding_pilot_1a import MODEL, REV, DP, QP, SIZES, DATA, INPUT, OUT, load_jsonl, qrels, trec, vec_queries, evaluate, save, write_trec


def make_query_groups(model, records):
    texts=[];groups={};long=[]
    for split,row in records:
        qid=row['id'];raw=row['query']
        n=len(model.tokenizer(QP+raw,add_special_tokens=True,truncation=False,verbose=False)['input_ids'])
        if n<=2048:
            index=len(texts);texts.append(raw)
            groups[f'{split}:head:{qid}']=[index];groups[f'{split}:windows:{qid}']=[index]
        else:
            head=next(chunk_document(qid,raw,model.tokenizer,QP,1900,0))
            windows=list(chunk_document(qid,raw,model.tokenizer,QP,1024,128))
            groups[f'{split}:head:{qid}']=[len(texts)];texts.append(head['content'])
            groups[f'{split}:windows:{qid}']=list(range(len(texts),len(texts)+len(windows)))
            texts.extend(chunk['content'] for chunk in windows)
            long.append({'split':split,'query_id':qid,'original_tokens':n,'head_tokens':head['input_tokens'],'windows':len(windows),'window_tokens':[c['input_tokens'] for c in windows]})
    return texts,groups,long


def main():
    domain=os.environ['RETECO_DOMAIN'];strategy=os.environ['RETECO_STRATEGY']
    if domain not in ('iota','economics','history','hsm'):raise ValueError('Invalid domain')
    if strategy not in SIZES:raise ValueError('Invalid strategy')
    batch_size=int(os.environ.get('RETECO_BATCH_SIZE','16'))
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    model=SentenceTransformer(MODEL,revision=REV,device='cuda',model_kwargs={'torch_dtype':torch.bfloat16})
    records=[(split,row) for split in ('train','dev') for row in load_jsonl(DATA/domain/f'examples_{split}.jsonl')]
    texts,groups,long=make_query_groups(model,records)
    vectors=vec_queries(model,texts)
    manifest={'domain':domain,'model':MODEL,'revision':REV,'dataset':'DataScience-UIBK/RETECO-SemEval2027@v1.1','strategy':strategy,'batch_size':batch_size,'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','long_queries':long,'query_variants':'head first 1900 raw tokens vs 1024/128 windows; maximum score per query','document_scoring':'maximum cosine over all chunks and query windows','top_k':100,'embedding_persisted':False}
    save(OUT/'manifest.json',manifest)
    w,o=SIZES[strategy]
    rankings,stats=rank_docs_batched(model,load_jsonl(DATA/domain/'documents.jsonl'),vectors,groups,w,o,DP,batch_size=batch_size,top_k=100)
    save(OUT/'stats.json',stats)
    for split in ('train','dev'):
        qids=[row['id'] for s,row in records if s==split]
        qr=qrels(DATA/domain/f'qrels_{split}.txt')
        for method in ('head','windows'):
            scores={qid:rankings[f'{split}:{method}:{qid}'] for qid in qids}
            write_trec(OUT/f'{domain}_{strategy}_{split}_{method}.trec',scores)
            save(OUT/f'{domain}_{strategy}_{split}_{method}_metrics.json',evaluate(qr,scores))
        baseline=trec(INPUT/domain/f'run_1a_{split}.trec')
        save(OUT/f'{domain}_bm25_{split}_metrics.json',evaluate(qr,{qid:{doc:score for _,doc,score in rows} for qid,rows in baseline.items()}))
    print(f'Completed {domain}/{strategy}',flush=True)


if __name__=='__main__':main()

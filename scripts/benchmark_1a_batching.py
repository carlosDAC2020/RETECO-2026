"""Benchmark the old and batched 1a encoder on reproducible domain samples."""
import json
import os
import random
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from embedding_pilot_1a import DP, MODEL, REV, load_jsonl, score_docs, vec_queries
from task_1a_batched import score_docs_batched

def sample_docs(path, count, seed):
    rng=random.Random(seed);sample=[]
    for index,doc in enumerate(load_jsonl(path)):
        if index<count:sample.append(doc)
        else:
            j=rng.randrange(index+1)
            if j<count:sample[j]=doc
    return sample

def main():
    if not torch.cuda.is_available():raise RuntimeError('GPU required')
    out=Path('/output')/os.environ['RETECO_RUN_LABEL'];out.mkdir(parents=True,exist_ok=True)
    model=SentenceTransformer(MODEL,revision=REV,device='cuda',model_kwargs={'torch_dtype':torch.bfloat16})
    qrows=list(load_jsonl(Path('/inputs/long_query_review.jsonl')))
    results={'model':MODEL,'revision':REV,'gpu':torch.cuda.get_device_name(0),'seed':42,'sampling':'256 uniform reservoir documents per domain; first 24 chunks of each document; same documents, inputs, prompts and model for each variant','scope':'speed and score consistency, not retrieval quality or official evaluation','domains':{}}
    # Warm up GPU and query path before timing individual implementations.
    vec_queries(model,['How did the situation change over time?'])
    model.encode_document(['A short reference document.'],batch_size=1,normalize_embeddings=True,show_progress_bar=False)
    for domain in ('economics','history'):
        docs=sample_docs(Path('/data/reteco_v1_1/track1_tempo')/domain/'documents.jsonl',256,42)
        rows=[x for x in qrows if x['domain']==domain]
        if not rows:raise ValueError('Missing query')
        row=rows[0]
        queries=vec_queries(model,[row['truncate_first_1900']['content']]+[x['content'] for x in row['windows_1024_128']])
        entry={'sample_documents':len(docs),'sample_ids':[d['id'] for d in docs],'query_id':row['query_id'],'window_query_count':len(queries),'runs':{}}
        for name,(window,overlap) in {'512_64':(512,64),'1024_128':(1024,128)}.items():
            torch.cuda.reset_peak_memory_stats()
            original,old=score_docs(model,docs,queries,window,overlap,max_chunks=24)
            old['peak_vram_bytes']=torch.cuda.max_memory_allocated()
            experiment={'per_document_batch_8':old,'batched':{}}
            for size in (8,16):
                torch.cuda.reset_peak_memory_stats()
                try:
                    new,stats=score_docs_batched(model,docs,queries,window,overlap,DP,batch_size=size,max_chunks=24)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    experiment['batched'][str(size)]={'error':'GPU out of memory'}
                    print(f'{domain} {name}: batch {size} out of memory',flush=True)
                    continue
                stats['peak_vram_bytes']=torch.cuda.max_memory_allocated()
                if set(original)!=set(new) or old['chunks_encoded']!=stats['chunks_encoded']:
                    raise ValueError('Batching changed documents or chunk counts')
                diff=max(float(np.max(np.abs(np.asarray(original[k])-np.asarray(new[k])))) for k in original)
                old_rank=sorted(original,key=lambda k:(-original[k][0],k))[:10]
                new_rank=sorted(new,key=lambda k:(-new[k][0],k))[:10]
                experiment['batched'][str(size)]={'stats':stats,'max_abs_score_delta':diff,'top10_overlap':len(set(old_rank)&set(new_rank)), 'speedup':round(old['elapsed_seconds']/stats['elapsed_seconds'],3)}
            entry['runs'][name]=experiment
            print(f'{domain} {name}: {json.dumps(experiment)}',flush=True)
        results['domains'][domain]=entry
        (out/'benchmark.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('Benchmark complete',flush=True)

if __name__=='__main__':main()

"""Measure EmbeddingGemma 2 text inference and long inputs; no retrieval evaluation."""
import json
import os
import random
from pathlib import Path
from time import monotonic
import numpy as np
import torch
import transformers
import sentence_transformers
from sentence_transformers import SentenceTransformer
from task_1a_chunking import chunk_document

MODEL='google/embeddinggemma-2'
REV='f9972ac22e696a105c482202646979e33e4b5a1e'
DP='title: none | text: '
QP='task: search result | query: '
MAX_INPUT=8192


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip():yield json.loads(line)


def reservoir(path,size,seed):
    rng=random.Random(seed);sample=[];total=0
    for index,doc in enumerate(read_jsonl(path)):
        total+=1
        if index<size:sample.append(doc)
        else:
            j=rng.randrange(index+1)
            if j<size:sample[j]=doc
    if len(sample)!=size:raise ValueError(f'Insufficient documents: {path}')
    return sample,total


def timed_encode(model,texts,prompt,batch_size):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=monotonic()
    array=np.asarray(model.encode(texts,prompt_name=prompt,batch_size=batch_size,normalize_embeddings=True,show_progress_bar=False),dtype=np.float32)
    torch.cuda.synchronize();elapsed=monotonic()-start
    if array.shape!=(len(texts),768) or not np.isfinite(array).all():raise ValueError(f'Invalid vectors for {prompt}: {array.shape}')
    norms=np.linalg.norm(array,axis=1)
    if not np.allclose(norms,1.0,atol=0.01):raise ValueError('Embeddings are not normalized')
    return array,{'inputs':len(texts),'elapsed_seconds':round(elapsed,3),'inputs_per_second':round(len(texts)/elapsed,3),'peak_vram_bytes':torch.cuda.max_memory_allocated(),'vectors_finite':True,'dimensions':768}


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('An NVIDIA GPU with bfloat16 support is required')
    out=Path('/output')/os.environ['RETECO_RUN_LABEL'];out.mkdir(parents=True,exist_ok=True)
    summary={'model':MODEL,'revision':REV,'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','config_kwargs':{'vision_config':None,'audio_config':None},'dataset':'DataScience-UIBK/RETECO-SemEval2027@v1.1','scope':'smoke and throughput, not retrieval quality','versions':{'torch':torch.__version__,'transformers':transformers.__version__,'sentence_transformers':sentence_transformers.__version__},'seed':42,'domains':{},'long_queries':[]}
    print('Loading text-only EmbeddingGemma 2',flush=True)
    model=SentenceTransformer(MODEL,revision=REV,device='cuda',model_kwargs={'torch_dtype':torch.bfloat16},config_kwargs={'vision_config':None,'audio_config':None})
    if model.prompts.get('SearchQuery')!=QP or model.prompts.get('Document')!=DP:raise ValueError('Unexpected prompt settings; inspect model configuration')
    model.max_seq_length=MAX_INPUT
    if model.max_seq_length!=MAX_INPUT:raise ValueError('Could not configure context length')
    tok=model.tokenizer
    if tok is None or not tok.is_fast:raise RuntimeError('Fast tokenizer required for verified chunk offsets')
    summary['prompts']={'SearchQuery':model.prompts['SearchQuery'],'Document':model.prompts['Document']}
    summary['max_seq_length']=model.max_seq_length
    model.encode(['Warm-up document.'],prompt_name='Document',batch_size=1,normalize_embeddings=True,show_progress_bar=False)
    for domain in ('iota','economics','history'):
        docs,total=reservoir(Path('/data/reteco_v1_1/track1_tempo')/domain/'documents.jsonl',128,42)
        batch=[];sampled=0;longest=max(docs,key=lambda d:len(d['content']))
        for doc in docs:
            count=0
            for chunk in chunk_document(doc['id'],doc['content'],tok,DP,512,64,max_input_tokens=MAX_INPUT):
                if count==24:
                    sampled+=1;break
                batch.append(chunk['content']);count+=1
        _,stats=timed_encode(model,batch,'Document',8)
        summary['domains'][domain]={'population_documents':total,'sample_documents':len(docs),'sample_ids':[x['id'] for x in docs],'chunk_window':512,'overlap':64,'max_chunks_per_document':24,'documents_limited':sampled,'embedding_stats':stats}
        print(f'{domain}: {len(docs)} docs, {len(batch)} fragments, {stats["inputs_per_second"]} fragments/s',flush=True)
        if domain=='history':
            first=next(chunk_document(longest['id'],longest['content'],tok,DP,4096,0,max_input_tokens=MAX_INPUT),None)
            if first:
                _,long_stats=timed_encode(model,[first['content']],'Document',1)
                summary['long_document_sample']={'domain':domain,'doc_id':longest['id'],'input_tokens':first['input_tokens'],'char_start':first['char_start'],'char_end':first['char_end'],'full_document_chars':len(longest['content']),'stats':long_stats}
    queries=list(read_jsonl(Path('/inputs/long_query_review.jsonl')))
    if len(queries)!=8:raise ValueError('Expected eight long queries')
    for row in queries:
        query=row['original_query']
        tokens=len(tok(QP+query,add_special_tokens=True,truncation=False,verbose=False)['input_ids'])
        info={'domain':row['domain'],'split':row['split'],'query_id':row['query_id'],'input_tokens':tokens,'within_8192':tokens<=MAX_INPUT}
        if tokens<=MAX_INPUT:
            _,stats=timed_encode(model,[query],'SearchQuery',1);info['stats']=stats
        else:info['status']='skipped: longer than context; no implicit truncation'
        summary['long_queries'].append(info)
        print(f"query {row['domain']}/{row['query_id']}: {tokens} tokens",flush=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('EmbeddingGemma 2 smoke complete',flush=True)


if __name__=='__main__':main()

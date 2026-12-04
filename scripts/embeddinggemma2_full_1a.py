"""Full-domain 1a comparison with EmbeddingGemma 2 and 512-token chunks."""
import os
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from task_1a_chunking import chunk_document
from task_1a_batched import rank_docs_batched
from embedding_pilot_1a import DP, QP, DATA, INPUT, OUT, load_jsonl, qrels, trec, evaluate, save, write_trec

MODEL='google/embeddinggemma-2'
REV='f9972ac22e696a105c482202646979e33e4b5a1e'
MAX_INPUT=8192


def query_groups(model,records):
    texts=[];groups={};long=[]
    for split,row in records:
        qid=row['id'];raw=row['query']
        n=len(model.tokenizer(QP+raw,add_special_tokens=True,truncation=False,verbose=False)['input_ids'])
        if n>MAX_INPUT:raise ValueError(f'Query {split}/{qid} has {n} tokens; needs explicit policy')
        full=len(texts);texts.append(raw)
        if n>2048:
            truncated=next(chunk_document(qid,raw,model.tokenizer,QP,1900,0,max_input_tokens=MAX_INPUT))
            head=len(texts);texts.append(truncated['content'])
            long.append({'split':split,'query_id':qid,'original_tokens':n,'head_tokens':truncated['input_tokens']})
        else:head=full
        groups[f'{split}:head:{qid}']=[head]
        groups[f'{split}:full:{qid}']=[full]
    return texts,groups,long


def main():
    domain=os.environ['RETECO_DOMAIN']
    if domain not in ('iota','economics','history'):raise ValueError('Invalid domain')
    batch_size=int(os.environ.get('RETECO_BATCH_SIZE','8'))
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():raise RuntimeError('GPU with bfloat16 required')
    model=SentenceTransformer(MODEL,revision=REV,device='cuda',model_kwargs={'torch_dtype':torch.bfloat16},config_kwargs={'vision_config':None,'audio_config':None})
    if model.prompts.get('query')!=QP or model.prompts.get('document')!=DP:raise ValueError('Unexpected query/document prompts')
    model.max_seq_length=MAX_INPUT
    if model.max_seq_length!=MAX_INPUT or not model.tokenizer.is_fast:raise ValueError('Context or fast tokenizer not available')
    records=[(split,row) for split in ('train','dev') for row in load_jsonl(DATA/domain/f'examples_{split}.jsonl')]
    texts,groups,long=query_groups(model,records)
    qv=np.asarray(model.encode(texts,prompt_name='SearchQuery',batch_size=1,normalize_embeddings=True,show_progress_bar=True),dtype=np.float32)
    if qv.shape!=(len(texts),768) or not np.isfinite(qv).all():raise ValueError('Invalid query vectors')
    manifest={'domain':domain,'model':MODEL,'revision':REV,'dataset':'DataScience-UIBK/RETECO-SemEval2027@v1.1','strategy':'512_64','batch_size':batch_size,'gpu':torch.cuda.get_device_name(0),'dtype':'bfloat16','context_length':MAX_INPUT,'long_queries':long,'query_variants':'head first 1900 raw tokens versus full query, using Gemma 2 tokenizer','document_scoring':'maximum cosine across all chunks','top_k':100,'embedding_persisted':False,'model_tokenizer_note':'512 tokens are defined by each model tokenizer; chunk boundaries differ from Gemma 300M'}
    save(OUT/'manifest.json',manifest)
    rankings,stats=rank_docs_batched(model,load_jsonl(DATA/domain/'documents.jsonl'),qv,groups,512,64,DP,batch_size=batch_size,top_k=100)
    save(OUT/'stats.json',stats)
    for split in ('train','dev'):
        qids=[row['id'] for s,row in records if s==split];qr=qrels(DATA/domain/f'qrels_{split}.txt')
        for method in ('head','full'):
            scores={qid:rankings[f'{split}:{method}:{qid}'] for qid in qids}
            write_trec(OUT/f'{domain}_gemma2_512_64_{split}_{method}.trec',scores)
            save(OUT/f'{domain}_gemma2_512_64_{split}_{method}_metrics.json',evaluate(qr,scores))
        baseline=trec(INPUT/domain/f'run_1a_{split}.trec')
        save(OUT/f'{domain}_bm25_{split}_metrics.json',evaluate(qr,{qid:{doc:score for _,doc,score in rows} for qid,rows in baseline.items()}))
    print(f'Completed Gemma 2: {domain}',flush=True)


if __name__=='__main__':main()

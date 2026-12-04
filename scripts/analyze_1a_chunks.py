"""Count token windows and produce reviewable alternatives for long queries."""
import argparse
import heapq
import json
from pathlib import Path
from transformers import AutoTokenizer
from task_1a_chunking import chunk_document

DOMAINS = ('bitcoin','cardano','economics','genealogy','history','hsm','iota','law','monero','politics','quant','travel','workplace')
MODEL='google/embeddinggemma-300m'
REVISION='57c266a740f537b4dc058e1b0cda161fd15afa75'
DOC_PREFIX='title: none | text: '
QUERY_PREFIX='task: search result | query: '
STRATEGIES={'512_64':(512,64),'1024_128':(1024,128)}

def chunk_count(n, window, overlap):
    if n == 0: return 0
    if n <= window: return 1
    step=window-overlap
    return 1+(n-window+step-1)//step

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--domains',nargs='+',choices=DOMAINS,default=list(DOMAINS))
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True)
    domains={};queries=[];extremes=[];sample_checks=[]
    for domain in args.domains:
        source=args.data/'track1_tempo'/domain
        counts={k:{'chunks':0,'documents_split':0,'empty_documents':0,'largest_document_chunks':0} for k in STRATEGIES}
        batch=[]; total=0;checked=False
        def process():
            nonlocal total,checked
            if not batch:return
            ids=tok([x['content'] for x in batch],add_special_tokens=False,truncation=False,return_attention_mask=False,verbose=False)['input_ids']
            for doc,tokens in zip(batch,ids):
                n=len(tokens);total+=1
                item={'domain':domain,'doc_id':doc['id'],'raw_tokens':n,'chunks':{}}
                for key,(window,overlap) in STRATEGIES.items():
                    c=chunk_count(n,window,overlap);r=counts[key]
                    r['chunks']+=c;r['documents_split']+=c>1;r['empty_documents']+=c==0;r['largest_document_chunks']=max(r['largest_document_chunks'],c);item['chunks'][key]=c
                item_key=(n,domain,doc['id'])
                if len(extremes)<20:heapq.heappush(extremes,(item_key,item))
                elif item_key>extremes[0][0]:heapq.heapreplace(extremes,(item_key,item))
                if not checked and 1024<n<=20000:
                    for key,(window,overlap) in STRATEGIES.items():
                        chunks=list(chunk_document(doc['id'],doc['content'],tok,DOC_PREFIX,window,overlap))
                        assert len(chunks)==chunk_count(n,window,overlap)
                        assert chunks[0]['char_start']==0 and chunks[-1]['char_end']==len(doc['content'])
                        assert all(a['char_end']>=b['char_start'] for a,b in zip(chunks,chunks[1:]))
                        sample_checks.append({'domain':domain,'doc_id':doc['id'],'strategy':key,'chunks':len(chunks),'max_input_tokens':max(c['input_tokens'] for c in chunks)})
                    checked=True
            batch.clear()
        with (source/'documents.jsonl').open(encoding='utf-8') as f:
            for line in f:
                batch.append(json.loads(line))
                if len(batch)==128:process()
        process();domains[domain]={'documents':total,'strategies':counts}
        for split in ('train','dev'):
            with (source/f'examples_{split}.jsonl').open(encoding='utf-8') as f:
                for line in f:
                    row=json.loads(line);text=row['query']
                    n=len(tok(QUERY_PREFIX+text,add_special_tokens=True,truncation=False,verbose=False)['input_ids'])
                    if n<=2048:continue
                    windows=list(chunk_document(row['id'],text,tok,QUERY_PREFIX,1024,128))
                    trunc=next(chunk_document(row['id'],text,tok,QUERY_PREFIX,1900,0))
                    queries.append({'domain':domain,'split':split,'query_id':row['id'],'original_input_tokens':n,'original_query':text,'truncate_first_1900':trunc,'windows_1024_128':windows})
        print(f'{domain}: {total} docs; ' + ', '.join(f"{k}={v['chunks']}" for k,v in counts.items()),flush=True)
    totals={k:{metric:sum(d['strategies'][k][metric] for d in domains.values()) for metric in ('chunks','documents_split','empty_documents')} for k in STRATEGIES}
    report={'model':MODEL,'revision':REVISION,'dataset_revision':'v1.1','method':'Exact counts from raw document token lengths using the window function; input token count of each generated chunk is verified only on selected sample documents. No embeddings or retrieval evaluation.',
            'document_count':sum(d['documents'] for d in domains.values()),'strategies':STRATEGIES,'totals':totals,'per_domain':domains,'long_query_count':len(queries),'long_queries':[{'domain':q['domain'],'split':q['split'],'query_id':q['query_id'],'original_input_tokens':q['original_input_tokens'],'windows':len(q['windows_1024_128'])} for q in queries], 'largest_documents':[item for _,item in sorted(extremes,reverse=True)],'sample_checks':sample_checks}
    (args.out/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    with (args.out/'long_query_review.jsonl').open('w',encoding='utf-8') as f:
        for q in queries:f.write(json.dumps(q,ensure_ascii=False)+'\n')
    print(json.dumps({'document_count':report['document_count'],'totals':totals,'long_query_count':len(queries),'sample_checks':len(sample_checks)},indent=2),flush=True)

if __name__=='__main__':main()

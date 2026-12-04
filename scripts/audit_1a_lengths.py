"""Measure full 1a corpus lengths with the pinned EmbeddingGemma tokenizer."""
import argparse
import json
import math
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from transformers import AutoTokenizer

DOMAINS = ('bitcoin','cardano','economics','genealogy','history','hsm','iota','law','monero','politics','quant','travel','workplace')

def stats(lengths):
    s = sorted(lengths)
    def pct(p): return s[max(0, math.ceil(len(s)*p)-1)]
    return {'count':len(s), 'max':s[-1], 'p50':pct(.5), 'p95':pct(.95), 'p99':pct(.99), 'over_2048':sum(x > 2048 for x in s)}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domains', nargs='+', default=list(DOMAINS), choices=DOMAINS)
    parser.add_argument('--config', type=Path, default=Path('experiments/task_1a/config.toml'))
    parser.add_argument('--data', type=Path, help='Dataset root, overriding config')
    parser.add_argument('--output', type=Path, help='Directory for per-domain reports')
    args=parser.parse_args()
    cfg=tomllib.loads(args.config.read_text(encoding='utf-8'))
    model=cfg['embedding']; data=(args.data or Path(cfg['dataset']['data_dir']))/'track1_tempo'
    out=args.output or (Path(cfg['storage']['output_root'])/'lengths');out.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(model['model_id'],revision=model['revision'],local_files_only=True)
    print('Tokenizador cargado; incluye prefijo y tokens especiales.',flush=True)
    for domain in args.domains:
        path=out/f'{domain}.json'
        if path.exists():
            previous=json.loads(path.read_text(encoding='utf-8'))
            if previous.get('model_revision')==model['revision'] and previous.get('document_prefix')==model['document_prefix']:
                print(f'{domain}: informe existente conservado',flush=True);continue
            raise SystemExit(f'Informe incompatible: {path}')
        lengths=[];max_id=None;maximum=-1;batch=[]
        def process():
            nonlocal maximum,max_id
            if not batch:return
            texts=[model['document_prefix']+x['content'] for x in batch]
            encoded=tokenizer(texts,add_special_tokens=True,truncation=False,return_attention_mask=False,verbose=False)['input_ids']
            for item,ids in zip(batch,encoded):
                n=len(ids);lengths.append(n)
                if n>maximum:maximum=n;max_id=item['id']
            batch.clear()
        with (data/domain/'documents.jsonl').open(encoding='utf-8') as f:
            for line in f:
                batch.append(json.loads(line))
                if len(batch)==128:process()
        process()
        queries={}
        for split in ('train','dev'):
            with (data/domain/f'examples_{split}.jsonl').open(encoding='utf-8') as f:
                records=[json.loads(line) for line in f]
            values=[len(tokenizer(model['query_prefix']+r['query'],add_special_tokens=True,truncation=False,verbose=False)['input_ids']) for r in records]
            queries[split]=stats(values)
        result={'domain':domain,'created_utc':datetime.now(timezone.utc).isoformat(),'model':model['model_id'],'model_revision':model['revision'],'dataset_revision':cfg['dataset']['revision'],'document_prefix':model['document_prefix'],'query_prefix':model['query_prefix'],'includes_special_tokens':True,'documents':stats(lengths),'longest_doc_id':max_id,'queries':queries}
        with path.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
        print(f"{domain}: {len(lengths)} documentos, máximo {maximum}, >2048: {result['documents']['over_2048']}",flush=True)

if __name__=='__main__':main()

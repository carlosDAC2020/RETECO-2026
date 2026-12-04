"""E05 step 1 (CPU, local): render queries for the LLM extractor. Reads only the `query` field."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from e04_llm_schema import build_prompt, render_query

DOMAINS = ('economics', 'history')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path('/data/reteco_v1_1'))
    ap.add_argument('--out', type=Path, default=Path('runs/experiments/task_1a/e04/llm_inputs'))
    ap.add_argument('--tokenizer', default='google/gemma-4-E4B-it')
    ap.add_argument('--tokenizer-revision', default='4ecc2ba63bcac23ba4a767fc87025b1450f84c9c')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision, local_files_only=True)
    except Exception as exc:  # tokenizer only improves the cost estimate
        print('tokenizer unavailable, token counts skipped:', type(exc).__name__)
        tok = None
    manifest = {'created_utc': datetime.now(timezone.utc).isoformat(), 'uses_gold_or_qrels_or_guidance': False, 'splits': {}}
    with (args.out / 'queries.jsonl').open('w', encoding='utf-8') as sink:
        for split in ('train', 'dev'):
            count = trunc = 0
            tokens = []
            for domain in DOMAINS:
                with (args.data / 'track1_tempo' / domain / f'examples_{split}.jsonl').open(encoding='utf-8') as f:
                    for line in f:
                        row = json.loads(line)
                        rendered = render_query(row['query'])   # only the query text is read
                        prompt = build_prompt(rendered['text'])
                        n = len(tok(prompt, add_special_tokens=True)['input_ids']) if tok else None
                        tokens.append(n)
                        sink.write(json.dumps({'key': f'{domain}|{row["id"]}', 'split': split, 'domain': domain, 'query_id': row['id'],
                                               'text': rendered['text'], 'chars': rendered['chars'], 'truncated': rendered['truncated'],
                                               'prompt_tokens': n}, ensure_ascii=False) + '\n')
                        count += 1
                        trunc += rendered['truncated']
            known = [t for t in tokens if t is not None]
            manifest['splits'][split] = {'queries': count, 'truncated_to_6000_chars': trunc,
                                         'prompt_tokens_mean': sum(known) / len(known) if known else None,
                                         'prompt_tokens_max': max(known) if known else None,
                                         'prompt_tokens_total': sum(known) if known else None}
            print(split, manifest['splits'][split], flush=True)
    manifest['sha256'] = hashlib.sha256((args.out / 'queries.jsonl').read_bytes()).hexdigest()
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

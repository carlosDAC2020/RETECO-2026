"""E04 GPU step: score (event_text, passage) pairs with a cross-encoder reranker.

Input  /inputs/pairs.jsonl  (no gold, qrels or guidance; built by e04_prepare_inputs.py)
Output /output/<label>/scores.jsonl  {pair_id, score}  raw logits, resumable
       /output/<label>/manifest.json
"""
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = 'BAAI/bge-reranker-v2-m3'
REVISION = '953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e'
MAX_LENGTH = 768
BATCH = int(os.environ.get('RETECO_BATCH_SIZE', '32'))


def main():
    out = Path('/output') / os.environ['RETECO_RUN_LABEL']
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required')
    rows = [json.loads(line) for line in open('/inputs/pairs.jsonl', encoding='utf-8')]
    done = set()
    scores_path = out / 'scores.jsonl'
    if scores_path.exists():
        done = {json.loads(line)['pair_id'] for line in open(scores_path, encoding='utf-8')}
    todo = [r for r in rows if r['pair_id'] not in done]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16).cuda().eval()
    if model.config.num_labels != 1:
        raise ValueError('Expected a single-logit reranker')
    # Longest first: an out-of-memory error appears immediately, and padding stays small elsewhere.
    todo.sort(key=lambda r: len(r['passage']) + len(r['event_text']), reverse=True)
    start, count = time.time(), 0
    with scores_path.open('a', encoding='utf-8') as sink:
        for i in range(0, len(todo), BATCH):
            batch = todo[i:i + BATCH]
            enc = tok([r['event_text'] for r in batch], [r['passage'] for r in batch], padding=True,
                      truncation='only_second', max_length=MAX_LENGTH, return_tensors='pt').to('cuda')
            with torch.inference_mode():
                logits = model(**enc).logits.squeeze(-1).float().cpu().tolist()
            if not all(x == x and abs(x) < 1e6 for x in logits):
                raise ValueError('Non-finite reranker score')
            for r, s in zip(batch, logits):
                sink.write(json.dumps({'pair_id': r['pair_id'], 'score': s}) + '\n')
            sink.flush()
            count += len(batch)
            if (i // BATCH) % 50 == 0:
                print(f'{count}/{len(todo)} pairs, {count / (time.time() - start):.1f} pairs/s', flush=True)
    total = sum(1 for _ in open(scores_path, encoding='utf-8'))
    if total != len(rows):
        raise ValueError(f'Expected {len(rows)} scores, found {total}')
    (out / 'manifest.json').write_text(json.dumps({
        'model': MODEL, 'revision': REVISION, 'dtype': 'float16', 'max_length': MAX_LENGTH, 'batch_size': BATCH,
        'pairs': len(rows), 'newly_scored': count, 'seconds': round(time.time() - start, 1),
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'query_input': 'event_text from the rule-based query parser', 'passage_input': 'best 320-word window'}, indent=2))
    print('Completed', flush=True)


if __name__ == '__main__':
    main()

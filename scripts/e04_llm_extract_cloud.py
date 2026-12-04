"""E05 GPU step: extract event + dated expressions with roles from each query (Gemma 4 E4B-it, vLLM).

Input  /inputs/queries.jsonl (rendered queries only; no gold, qrels or guidance)
Output /output/<label>/extractions.jsonl  one row per query, resumable
       /output/<label>/manifest.json
"""
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, '/scripts')
from e04_llm_schema import SCHEMA, build_prompt, parse_and_validate  # noqa: E402

MODEL_ID = 'google/gemma-4-E4B-it'
MODEL_REVISION = '4ecc2ba63bcac23ba4a767fc87025b1450f84c9c'


def main():
    from vllm import LLM, SamplingParams, __version__ as vllm_version
    import torch
    label = os.environ['RETECO_RUN_LABEL']
    splits = set(os.environ.get('RETECO_SPLITS', 'train').split(','))
    limit = int(os.environ.get('RETECO_LIMIT', '0'))
    batch = int(os.environ.get('RETECO_BATCH_SIZE', '16'))
    max_new = int(os.environ.get('RETECO_MAX_NEW_TOKENS', '320'))
    out = Path('/output') / label
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open('/inputs/queries.jsonl', encoding='utf-8')]
    rows = [r for r in rows if r['split'] in splits]
    if limit:  # deterministic sample for smoke runs
        rows = sorted(rows, key=lambda r: hashlib.sha256(r['key'].encode()).hexdigest())[:limit]
    path = out / 'extractions.jsonl'
    done = {json.loads(line)['key'] for line in open(path, encoding='utf-8')} if path.exists() else set()
    todo = [r for r in rows if r['key'] not in done]
    llm = LLM(model=MODEL_ID, revision=MODEL_REVISION, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.90,
              max_num_seqs=batch, limit_mm_per_prompt={'image': 0, 'audio': 0}, enforce_eager=True)
    guided = True
    try:
        from vllm.sampling_params import StructuredOutputsParams
        sampling = SamplingParams(temperature=0.0, max_tokens=max_new, seed=42,
                                  structured_outputs=StructuredOutputsParams(json=SCHEMA))
    except Exception as exc:  # fall back to free generation + strict validation
        print('structured outputs unavailable:', type(exc).__name__, exc, flush=True)
        guided = False
        sampling = SamplingParams(temperature=0.0, max_tokens=max_new, seed=42)
    started = time.monotonic()
    stats = {'ok': 0, 'invalid': 0, 'truncated_output': 0}
    with path.open('a', encoding='utf-8') as sink:
        for i in range(0, len(todo), batch):
            chunk = todo[i:i + batch]
            outputs = llm.chat([[{'role': 'user', 'content': build_prompt(r['text'])}] for r in chunk],
                               sampling_params=sampling, use_tqdm=False,
                               chat_template_kwargs={'enable_thinking': False})
            for r, o in zip(chunk, outputs):
                g = o.outputs[0]
                extraction, issues = parse_and_validate(g.text, r['text'])
                stats['ok' if extraction else 'invalid'] += 1
                stats['truncated_output'] += g.finish_reason == 'length'
                sink.write(json.dumps({'key': r['key'], 'split': r['split'], 'raw': g.text, 'extraction': extraction,
                                       'issues': issues, 'finish_reason': g.finish_reason,
                                       'prompt_tokens': len(o.prompt_token_ids),
                                       'completion_tokens': len(g.token_ids)}, ensure_ascii=False) + '\n')
            sink.flush()
            print(f'{min(i + batch, len(todo))}/{len(todo)} queries, {time.monotonic() - started:.0f}s, {stats}', flush=True)
    total = sum(1 for _ in open(path, encoding='utf-8'))
    if total != len(rows):
        raise ValueError(f'Expected {len(rows)} extractions, found {total}')
    manifest = {'model': MODEL_ID, 'revision': MODEL_REVISION, 'vllm': vllm_version, 'gpu': torch.cuda.get_device_name(0),
                'splits': sorted(splits), 'limit': limit, 'queries': len(rows), 'newly_processed': len(todo),
                'structured_outputs': guided, 'batch_size': batch, 'max_new_tokens': max_new, 'temperature': 0.0,
                'enable_thinking': False, 'seconds_generation': round(time.monotonic() - started, 1),
                'finished_utc': datetime.now(timezone.utc).isoformat(), **stats,
                'inputs_sha256': hashlib.sha256(open('/inputs/queries.jsonl', 'rb').read()).hexdigest()}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('Completed', flush=True)


if __name__ == '__main__':
    main()

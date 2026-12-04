#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=true
label="${RETECO_RUN_LABEL:?missing run label}"
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out="/output/$label"
mkdir -p "$out/lengths"
trap 'code=$?; printf "%s\n" "$code" > "$out/exit_code.txt"' EXIT
exec > >(tee -a "$out/job.log") 2>&1
python -m pip install --no-cache-dir 'transformers==5.22.2' 'huggingface_hub[cli]==2.4.0'
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --revision v1.1 --include 'track1_tempo/*' --local-dir /tmp/reteco_v1_1
python - <<'PY'
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained('google/embeddinggemma-300m',revision='57c266a740f537b4dc058e1b0cda161fd15afa75')
PY
cp -n /previous/*.json "$out/lengths/" 2>/dev/null || true
python /scripts/audit_1a_lengths.py --config /config/config.toml --data /tmp/reteco_v1_1 --output "$out/lengths"
python - "$out" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1]); files=sorted((root/'lengths').glob('*.json'))
if len(files)!=13: raise SystemExit(f'Expected 13 reports, got {len(files)}')
reports=[json.loads(p.read_text(encoding='utf-8')) for p in files]
largest=max(reports,key=lambda x:x['documents']['max'])
summary={'domains':len(reports),'documents':sum(x['documents']['count'] for x in reports),
         'documents_over_2048':sum(x['documents']['over_2048'] for x in reports),
         'largest_document':{'domain':largest['domain'],'id':largest['longest_doc_id'],'tokens_with_prefix':largest['documents']['max']},
         'per_domain':{x['domain']:x['documents'] for x in reports}}
(root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary,indent=2))
PY
echo 'Auditoría finalizada.'

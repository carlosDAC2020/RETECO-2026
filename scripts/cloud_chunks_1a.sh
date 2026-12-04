#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=true
label="${RETECO_RUN_LABEL:?missing run label}"
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out="/output/$label"
mkdir -p "$out"
trap 'code=$?; printf "%s\n" "$code" > "$out/exit_code.txt"' EXIT
exec > >(tee -a "$out/job.log") 2>&1
python -m pip install --no-cache-dir 'transformers==5.22.2' 'huggingface_hub[cli]==2.4.0'
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --revision v1.1 --include 'track1_tempo/*' --local-dir /tmp/reteco_v1_1
python - <<'PY'
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained('google/embeddinggemma-300m',revision='57c266a740f537b4dc058e1b0cda161fd15afa75')
PY
python /scripts/analyze_1a_chunks.py --data /tmp/reteco_v1_1 --out "$out"
echo 'Análisis de fragmentación completado.'

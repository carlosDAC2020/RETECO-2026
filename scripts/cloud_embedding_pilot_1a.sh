#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=true
label="${RETECO_RUN_LABEL:?missing run label}"
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out="/output/$label"
mkdir -p "$out"
trap 'code=$?; printf "%s\n" "$code" > "$out/exit_code.txt"' EXIT
exec > >(tee -a "$out/job.log") 2>&1
python -m pip install --no-cache-dir 'sentence-transformers==5.2.3' 'transformers==5.22.2' 'huggingface_hub[cli]==2.4.0' 'pytrec-eval-terrier==0.5.11'
python -m pip check
python -m pip freeze > "$out/python_packages.txt"
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --revision v1.1 --include 'track1_tempo/*' --local-dir /data/reteco_v1_1
python /scripts/embedding_pilot_1a.py
echo 'Piloto completo.'

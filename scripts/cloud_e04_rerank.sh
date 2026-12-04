#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_DISABLE_XET=1 TOKENIZERS_PARALLELISM=true
label="${RETECO_RUN_LABEL:?missing run label}"
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out="/output/$label"; mkdir -p "$out"
trap 'code=$?; printf "%s\n" "$code" > "$out/exit_code.txt"' EXIT
exec > >(tee -a "$out/job.log") 2>&1
python -m pip install --no-cache-dir 'transformers==5.22.2' 'sentencepiece==0.2.1' 'protobuf<7'
python -m pip freeze > "$out/python_packages.txt"
python /scripts/e04_rerank_cloud.py

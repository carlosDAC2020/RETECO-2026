#!/usr/bin/env bash
set -euo pipefail
label="${RETECO_RUN_LABEL:?missing run label}"
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
out="/output/$label"; mkdir -p "$out"
trap 'code=$?; printf "%s\n" "$code" > "$out/exit_code.txt"' EXIT
exec > >(tee -a "$out/job.log") 2>&1
python3 -c 'import torch, vllm; print("torch", torch.__version__, "vllm", vllm.__version__, "CUDA", torch.cuda.is_available())'
python3 /scripts/e04_llm_extract_cloud.py

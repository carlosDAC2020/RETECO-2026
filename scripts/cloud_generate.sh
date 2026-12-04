#!/usr/bin/env bash
set -euo pipefail

label="${RETECO_RUN_LABEL:?RETECO_RUN_LABEL is required}"
if [[ ! "$label" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "Invalid run label" >&2
  exit 2
fi
out="/output/$label"
mkdir -p "$out"
on_exit() {
  code=$?
  printf '%s\n' "$code" > "$out/exit_code.txt"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$out/finished_utc.txt"
}
trap on_exit EXIT
exec > >(tee -a "$out/job.log") 2>&1

python3 --version
python3 -c 'import torch, vllm; print("torch", torch.__version__, "vllm", vllm.__version__, "CUDA", torch.cuda.is_available())'
python3 /scripts/cloud_generate.py

#!/usr/bin/env bash
set -euo pipefail

# Runs inside a Hugging Face Job. /scripts and /docker are uploaded read-only;
# /output is a read-write mount backed by a private Jobs artifacts bucket.
scope="${RETECO_SCOPE:-smoke}"
run_label="${RETECO_RUN_LABEL:?RETECO_RUN_LABEL is required}"
if [[ ! "$run_label" =~ ^[a-zA-Z0-9_-]+$ ]]; then
  echo "Invalid run label" >&2
  exit 2
fi
if [[ "$scope" != smoke && "$scope" != full ]]; then
  echo "RETECO_SCOPE must be smoke or full" >&2
  exit 2
fi

out="/output/$run_label"
data_dir="/tmp/reteco_v1_1"
mkdir -p "$out"
on_exit() {
  code=$?
  printf '%s\n' "$code" > "$out/exit_code.txt"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$out/finished_utc.txt"
}
trap on_exit EXIT
exec > >(tee -a "$out/job.log") 2>&1

echo "RETECO BM25 scope=$scope label=$run_label"
date -u +%Y-%m-%dT%H:%M:%SZ | tee "$out/started_utc.txt"
java -version

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
  python3 python3-venv python3-dev build-essential git libgomp1 ca-certificates

# Match the uv and Python major/minor versions used by the local Docker image.
curl -LsSf https://astral.sh/uv/0.13.7/install.sh | sh
export PATH="/root/.local/bin:/opt/venv/bin:$PATH"
export VIRTUAL_ENV=/opt/venv
export UV_PYTHON_DOWNLOADS=0
export UV_LINK_MODE=copy
uv venv "$VIRTUAL_ENV" --python /usr/bin/python3
uv pip install 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install -r /docker/requirements.lock.txt
uv pip check

upstream_commit=7ee8acfa711639290bed5ff5b5a5aad9480ba539
git init -q /opt/RETECO
git -C /opt/RETECO remote add origin https://github.com/DataScienceUIBK/RETECO.git
git -C /opt/RETECO fetch -q --depth 1 origin "$upstream_commit"
git -C /opt/RETECO checkout -q --detach FETCH_HEAD

hf download DataScience-UIBK/RETECO-SemEval2027 \
  --repo-type dataset --revision v1.1 --local-dir "$data_dir"
python /scripts/verify_data.py "$data_dir"

python - "$out" "$scope" "$run_label" "$upstream_commit" <<'PY'
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

out, scope, label, commit = sys.argv[1:]
manifest = {
    "run_label": label,
    "scope": scope,
    "started_utc": datetime.now(timezone.utc).isoformat(),
    "dataset": "DataScience-UIBK/RETECO-SemEval2027@v1.1",
    "baseline_repo": "DataScienceUIBK/RETECO",
    "baseline_commit": commit,
    "image": "eclipse-temurin:21-jdk-noble",
    "python": platform.python_version(),
    "splits": ["train", "dev"],
    "tracks": {"track1_tempo": ["iota"], "track2_recor": ["drones"]}
              if scope == "smoke" else "all public domains",
}
Path(out, "manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
)
PY
uv pip freeze > "$out/python_packages.txt"

if [[ "$scope" == smoke ]]; then
  python /opt/RETECO/starter_kit/official_baseline.py \
    --data "$data_dir" --out "$out/baseline" \
    --track1 iota --track2 drones --splits train dev
else
  python /opt/RETECO/starter_kit/official_baseline.py \
    --data "$data_dir" --out "$out/baseline" --splits train dev
fi

test -s "$out/baseline/summary.json"
echo "Completed: $out/baseline/summary.json"

#!/usr/bin/env bash
set -euo pipefail

dataset_id="DataScience-UIBK/RETECO-SemEval2027"
revision="${RETECO_DATA_REVISION:-v1.1}"
target="${RETECO_DATA_DIR:-/data/reteco_v1_1}"

mkdir -p "$target"
echo "Downloading ${dataset_id}@${revision} to ${target}"
hf download "$dataset_id" \
  --repo-type dataset \
  --revision "$revision" \
  --local-dir "$target"

python /workspace/scripts/verify_data.py "$target"

mirror="/workspace/data/reteco_v1_1"
mkdir -p "$mirror"
echo "Mirroring dataset into ${mirror} for Windows access"
cp -ru "$target/." "$mirror/"
python /workspace/scripts/verify_data.py "$mirror"

#!/usr/bin/env bash
set -euo pipefail

target="/workspace/upstream/RECOR"
commit="ba054605492da40139799300aa5dbed271e1d7e8"

if [ -d "$target/.git" ]; then
  actual="$(git -C "$target" rev-parse HEAD)"
  if [ "$actual" = "$commit" ]; then
    echo "RECOR source already available at $commit"
    exit 0
  fi
  echo "Existing RECOR checkout has a different commit: $actual" >&2
  exit 1
fi

mkdir -p "$(dirname "$target")"
git init -q "$target"
git -C "$target" remote add origin https://github.com/RECOR-Benchmark/RECOR.git
git -C "$target" fetch --depth 1 origin "$commit"
git -C "$target" checkout --detach FETCH_HEAD
echo "RECOR source ready at $target ($commit)"

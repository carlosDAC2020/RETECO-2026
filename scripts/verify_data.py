"""Check that every RETECO v1.1 domain has the files needed to begin work."""

from pathlib import Path
import sys


TRACK1 = (
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace",
)
TRACK2 = (
    "biology", "drones", "earth_science", "economics", "hardware", "law",
    "medicalsciences", "politics", "psychology", "robotics",
    "sustainable_living",
)
T1_FILES = (
    "documents.jsonl", "duplicate_map.json", "examples_train.jsonl",
    "examples_dev.jsonl", "steps_train.jsonl", "steps_dev.jsonl",
    "qrels_train.txt", "qrels_dev.txt", "qrels_steps_train.txt",
    "qrels_steps_dev.txt",
)
T2_FILES = (
    "documents.jsonl", "benchmark_train.json", "benchmark_dev.json",
    "qrels_train.txt", "qrels_dev.txt",
)


def main() -> int:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/data/reteco_v1_1")
    required = [root / "split_manifest.json"]
    required += [root / "track1_tempo" / d / name for d in TRACK1 for name in T1_FILES]
    required += [root / "track2_recor" / d / name for d in TRACK2 for name in T2_FILES]
    missing = [str(path.relative_to(root)) for path in required if not path.is_file() or path.stat().st_size == 0]
    if missing:
        print(f"Data verification failed: {len(missing)} missing or empty files", file=sys.stderr)
        for name in missing[:25]:
            print(f"  {name}", file=sys.stderr)
        return 1
    print(f"Data files verified: {len(TRACK1)} TEMPO and {len(TRACK2)} RECOR domains in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

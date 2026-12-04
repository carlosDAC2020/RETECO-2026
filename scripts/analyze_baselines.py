"""Summarize official BM25 runs downloaded from Hugging Face Jobs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


FIELDS = ("NDCG@10", "MAP@10", "Recall@10", "MRR")
CSV_FIELDS = ("run", "track", "domain", "task_split", "num_topics", *FIELDS)


def load_rows(summary_path: Path, run_name: str) -> list[dict]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rows = []
    for track, domains in summary["per_domain"].items():
        for domain, tasks in domains.items():
            for task_split, metrics in tasks.items():
                rows.append(
                    {
                        "run": run_name,
                        "track": track,
                        "domain": domain,
                        "task_split": task_split,
                        "num_topics": metrics["num_topics"],
                        **{field: metrics[field] for field in FIELDS},
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/analysis"))
    args = parser.parse_args()

    sources = []
    local = args.runs / "baseline" / "summary.json"
    if local.is_file():
        sources.append((local, "local"))
    sources += [
        (path, path.parents[1].name)
        for path in sorted((args.runs / "cloud").glob("*/baseline/summary.json"))
    ]
    if not sources:
        parser.error("No summary.json files found under the runs directory")

    rows = [row for path, name in sources for row in load_rows(path, name)]
    rows.sort(key=lambda r: (r["run"], r["track"], r["domain"], r["task_split"]))
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["run"], row["track"], row["task_split"])].append(row)
    macros = []
    for (run, track, task_split), group in sorted(grouped.items()):
        macros.append(
            {
                "run": run,
                "track": track,
                "domain": "MACRO",
                "task_split": task_split,
                "num_topics": sum(row["num_topics"] for row in group),
                **{field: round(mean(row[field] for row in group), 5) for field in FIELDS},
            }
        )

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "domain_metrics.csv", rows)
    write_csv(args.out / "macro_metrics.csv", macros)

    lines = [
        "# Baselines BM25 de RETECO",
        "",
        "Medias macro entre dominios; `num_topics` suma las consultas.",
        "",
        "| Corrida | Track | Subtarea | Dominios | nDCG@10 | MAP@10 | Recall@10 | MRR |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in macros:
        if not row["task_split"].endswith("_dev"):
            continue
        domain_count = len(grouped[(row["run"], row["track"], row["task_split"])])
        lines.append(
            f"| {row['run']} | {row['track']} | {row['task_split']} | "
            f"{domain_count} | {row['NDCG@10']:.4f} | {row['MAP@10']:.4f} | "
            f"{row['Recall@10']:.4f} | {row['MRR']:.4f} |"
        )
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Analyzed {len(sources)} runs: {len(rows)} domain/task rows")
    print(f"Wrote {args.out / 'report.md'}")


if __name__ == "__main__":
    main()

"""Create a diagnostic review of Gemma responses; not the official RETECO judge."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def lcs_f1(reference: str, answer: str) -> float:
    a = re.findall(r"\w+", reference.lower())
    b = re.findall(r"\w+", answer.lower())
    if not a or not b:
        return 0.0
    previous = [0] * (len(b) + 1)
    for token in a:
        current = [0]
        for index, other in enumerate(b, 1):
            current.append(
                previous[index - 1] + 1
                if token == other
                else max(previous[index], current[-1])
            )
        previous = current
    return 2 * previous[-1] / (len(a) + len(b))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/data/reteco_v1_1"))
    parser.add_argument("--out", type=Path, default=Path("runs/analysis/generation"))
    args = parser.parse_args()

    source = args.data / "track2_recor" / "drones" / "benchmark_dev.json"
    conversations = json.loads(source.read_text(encoding="utf-8"))
    reference = {
        f"{conversation['id']}_turn_{turn['turn_id']}": {
            "question": turn["query"],
            "reference": turn["answer"],
            "gold_doc_ids": turn["gold_doc_ids"],
        }
        for conversation in conversations
        for turn in conversation["turns"]
    }
    by_task = {}
    detail_by_task = {}
    for task in ("2b", "2c"):
        by_task[task] = {row["turn_id"]: row for row in read_jsonl(args.run_dir / f"answers_{task}.jsonl")}
        detail_by_task[task] = {
            row["turn_id"]: row for row in read_jsonl(args.run_dir / f"details_{task}.jsonl")
        }
        if set(by_task[task]) != set(reference) or set(detail_by_task[task]) != set(reference):
            raise ValueError(f"{task} turn IDs do not match drones/dev")

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = {"run": args.run_dir.name, "turns": len(reference), "tasks": {}}
    for task in ("2b", "2c"):
        answers = [by_task[task][turn_id]["answer"] for turn_id in reference]
        details = [detail_by_task[task][turn_id] for turn_id in reference]
        scores = [lcs_f1(reference[turn_id]["reference"], by_task[task][turn_id]["answer"]) for turn_id in reference]
        summary["tasks"][task] = {
            "answers": len(answers),
            "average_answer_words": round(mean(len(answer.split()) for answer in answers), 1),
            "average_prompt_tokens": round(mean(item["prompt_tokens"] for item in details), 1),
            "average_completion_tokens": round(mean(item["completion_tokens"] for item in details), 1),
            "finish_reasons": dict(Counter(item["finish_reason"] for item in details)),
            "average_token_lcs_f1": round(mean(scores), 4),
        }
    coverages = []
    for turn_id, item in reference.items():
        gold = set(item["gold_doc_ids"])
        retrieved = set(detail_by_task["2c"][turn_id]["passage_ids"])
        coverages.append(len(gold & retrieved) / len(gold))
    summary["tasks"]["2c"]["retrieval_hit_at_5"] = round(
        sum(coverage > 0 for coverage in coverages) / len(coverages), 4
    )
    summary["tasks"]["2c"]["average_gold_coverage_at_5"] = round(mean(coverages), 4)
    for turn_id, item in reference.items():
        rows.append(
            {
                "turn_id": turn_id,
                "question": item["question"],
                "reference": item["reference"],
                "answer_2b": by_task["2b"][turn_id]["answer"],
                "answer_2c": by_task["2c"][turn_id]["answer"],
                "gold_passage_ids": " ".join(detail_by_task["2b"][turn_id]["passage_ids"]),
                "retrieved_passage_ids": " ".join(detail_by_task["2c"][turn_id]["passage_ids"]),
                "gold_coverage_at_5": round(
                    len(set(item["gold_doc_ids"]) & set(detail_by_task["2c"][turn_id]["passage_ids"]))
                    / len(set(item["gold_doc_ids"])),
                    4,
                ),
                "token_lcs_f1_2b": round(lcs_f1(item["reference"], by_task["2b"][turn_id]["answer"]), 4),
                "token_lcs_f1_2c": round(lcs_f1(item["reference"], by_task["2c"][turn_id]["answer"]), 4),
            }
        )
    with (args.out / "turn_review.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.out / 'turn_review.csv'}")


if __name__ == "__main__":
    main()

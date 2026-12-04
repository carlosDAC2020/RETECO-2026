"""Validate the review and compare saved rankings on its annotated pairs."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from sample_1a_event_time_review import rows


LABELS = Path("experiments/task_1a/event_time_review_labels.tsv")
DATA = Path("runs/analysis/event_time_review_1a")
REVIEWED_SAMPLE = "73d2d7b0f98d8e7e6aa7851c6f83593d540137fd0f92150f96393c376c66e961"


def supports(label):
    return label["evidence"] == "direct" and label["time"] == "compatible"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    args = parser.parse_args()
    sample_path = args.data / "sample.jsonl"
    if sha256(sample_path.read_bytes()).hexdigest() != REVIEWED_SAMPLE:
        raise ValueError("This sample differs from the one used for the review labels")
    sample = list(rows(sample_path))
    with LABELS.open(encoding="utf-8", newline="") as source:
        entries = list(csv.DictReader(source, delimiter="\t"))
    labels = {(int(r["case"]), int(r["passage"])): r for r in entries}
    expected = {(c["case"], i) for c in sample for i in range(1, len(c["pairs"])+1)}
    if len(expected) != 60 or len(labels) != len(entries) or labels.keys() != expected:
        raise ValueError("Expected exactly one label for each of 60 reviewed pairs")
    if len({(c["domain"], c["query_id"]) for c in sample}) != 30:
        raise ValueError("Expected 30 distinct train queries")
    if any(r["evidence"] not in {"direct", "partial", "none"} or
           r["time"] not in {"compatible", "wrong", "unknown", "not_required"} or not r["note"]
           for r in entries):
        raise ValueError("Unexpected or incomplete review label")

    counts = Counter()
    comparisons = []
    for case in sample:
        assert len(case["pairs"]) == 2
        pair_labels = [labels[case["case"], i] for i in (1, 2)]
        support = [supports(r) for r in pair_labels]
        counts["queries_reviewed"] += 1
        counts["queries_e04_sampled_target"] += case["e04_target_for_sampling"]
        if any(r["time"] == "not_required" for r in pair_labels):
            assert all(r["time"] == "not_required" for r in pair_labels)
            counts["queries_no_calendar_constraint"] += 1
        for pair, label in zip(case["pairs"], pair_labels):
            counts["direct_compatible_gold" if pair["gold"] else "direct_compatible_unmarked"] += supports(label)
        if sum(support) == 1:
            index = support.index(True)
            favored = case["pairs"][index]
            other = case["pairs"][1-index]
            comparisons.append({"case": case["case"], "domain": case["domain"],
                                "query_id": case["query_id"], "preferred_slot": index+1,
                                "other_time": pair_labels[1-index]["time"],
                                "gemma_agrees": favored["gemma_rank"] < other["gemma_rank"],
                                "bge_mixture_agrees": favored["bge_mixture_rank"] < other["bge_mixture_rank"]})
    result = {"split": "train", "counts": dict(counts), "pairs_reviewed": len(labels),
              "time_labels": dict(Counter(r["time"] for r in entries)),
              "evidence_labels": dict(Counter(r["evidence"] for r in entries)),
              "comparisons": {"queries": len(comparisons),
                              "gemma_agrees": sum(r["gemma_agrees"] for r in comparisons),
                              "bge_mixture_agrees": sum(r["bge_mixture_agrees"] for r in comparisons),
                              "cases": comparisons}}
    (args.data / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "comparisons"}, indent=2))
    print(json.dumps({k: v for k, v in result["comparisons"].items() if k != "cases"}, indent=2))


if __name__ == "__main__":
    main()

"""Prepare a reproducible train-only review from the saved E04 rankings."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


RUN = Path("runs/experiments/task_1a/e04/runs/e04-train-20261112T212248")
INPUTS = Path("runs/experiments/task_1a/e04/inputs_train")
DOMAINS = ("economics", "history")
GROUPS = ("hit_top10", "hit_11_100", "miss_top100")


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def trec(path):
    ranking = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            query, _, document, rank, score, _ = line.split()
            if int(rank) != len(ranking[query]) + 1:
                raise ValueError(f"Unexpected rank in {path}: {query}, {rank}")
            ranking[query].append((document, float(score)))
    return ranking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/reteco_v1_1"))
    parser.add_argument("--out", type=Path, default=Path("runs/analysis/event_time_review_1a"))
    args = parser.parse_args()
    parsed = {(r["domain"], r["query_id"]): r for r in rows(INPUTS / "queries.jsonl")}
    result = []
    pending = {}
    for domain in DOMAINS:
        directory = args.data / "track1_tempo" / domain
        examples = {r["id"]: r for r in rows(directory / "examples_train.jsonl")}
        gemma = trec(RUN / f"{domain}_train_A.trec")
        bge = trec(RUN / f"{domain}_train_B.trec")
        if set(examples) != set(gemma) or set(examples) != set(bge):
            raise ValueError(f"Inconsistent train query IDs in {domain}")
        strata = defaultdict(list)
        for query, ranked in gemma.items():
            gold = set(examples[query]["gold_ids"])
            hits = [i for i, (doc, _) in enumerate(ranked, 1) if doc in gold]
            group = ("hit_top10" if hits and min(hits) <= 10 else
                     "hit_11_100" if hits else "miss_top100")
            target = bool(parsed[domain, query]["targets"])
            strata[group, target].append(query)

        for group in GROUPS:
            with_target = min(4, len(strata[group, True]))
            for target, count in ((True, with_target), (False, 5-with_target)):
                ordered = sorted(strata[group, target],
                                 key=lambda q: sha256(f"event-time-v1|{domain}|{q}".encode()).digest())
                if len(ordered) < count:
                    raise ValueError(f"Insufficient sample for {domain}/{group}/{target}")
                for query in ordered[:count]:
                    gold = set(examples[query]["gold_ids"])
                    rank_gemma = {doc: i for i, (doc, _) in enumerate(gemma[query], 1)}
                    rank_bge = {doc: i for i, (doc, _) in enumerate(bge[query], 1)}
                    if rank_gemma.keys() != rank_bge.keys():
                        raise ValueError(f"Candidate pools differ for {domain}/{query}")
                    selected = []
                    best_gold = next((doc for doc, _ in bge[query] if doc in gold), None)
                    if best_gold:
                        selected.append(best_gold)
                    selected.extend([doc for doc, _ in bge[query] if doc not in gold][:2-len(selected)])
                    # Alternate presentation order deterministically so slot is not a label.
                    selected.sort(key=lambda doc: sha256(f"{query}|{doc}".encode()).digest())
                    case = {"case": len(result)+1, "domain": domain, "query_id": query,
                            "group": group, "e04_target_for_sampling": target,
                            "query": examples[query]["query"], "pairs": []}
                    for doc in selected:
                        pair = {"doc_id": doc, "gold": doc in gold, "gemma_rank": rank_gemma[doc],
                                "bge_mixture_rank": rank_bge[doc]}
                        case["pairs"].append(pair)
                        pending[f"{domain}|{query}|{doc}"] = pair
                    result.append(case)
    for row in rows(INPUTS / "pairs.jsonl"):
        if row["pair_id"] in pending:
            pending.pop(row["pair_id"])["passage"] = row["passage"]
            if not pending:
                break
    if pending:
        raise ValueError(f"{len(pending)} sampled passages are missing")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "sample.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for case in result:
            stream.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"{len(result)} train queries, {sum(len(c['pairs']) for c in result)} pairs")


if __name__ == "__main__":
    main()

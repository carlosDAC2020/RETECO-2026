"""Build model-independent 2b/2c prompts for review; does not call a model."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def load_rankings(path: Path) -> dict[str, list[str]]:
    rankings = defaultdict(list)
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f"Invalid TREC row at {path}:{line_number}")
        rankings[parts[0]].append(parts[2])
    return rankings


def make_prompt(history: str, query: str, evidence: list[dict]) -> str:
    passages = "\n\n".join(
        f"[{index}] Passage ID: {item['doc_id']}\n{item['content']}"
        for index, item in enumerate(evidence, 1)
    )
    return (
        "You are answering a question in an ongoing conversation. "
        "Use only the supplied passages as factual evidence. "
        "Answer the current question directly and concisely in English. "
        "If the passages do not support a claim, acknowledge the uncertainty.\n\n"
        f"Conversation so far:\n{history}\n\n"
        f"Current question:\n{query}\n\n"
        f"Evidence passages:\n{passages}\n\n"
        "Answer:"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/data/reteco_v1_1"))
    parser.add_argument("--domain", default="drones")
    parser.add_argument("--split", choices=("train", "dev"), default="dev")
    parser.add_argument("--mode", choices=("gold", "retrieved"), required=True)
    parser.add_argument("--ranking", type=Path)
    parser.add_argument("--allow-missing-gold", action="store_true")
    parser.add_argument("--max-chars-per-doc", type=int, default=3500)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_chars_per_doc < 1:
        parser.error("--max-chars-per-doc must be positive")
    if args.mode == "retrieved" and not args.ranking:
        parser.error("--ranking is required for retrieved mode")

    domain_dir = args.data / "track2_recor" / args.domain
    conversations = json.loads(
        (domain_dir / f"benchmark_{args.split}.json").read_text(encoding="utf-8")
    )
    rankings = load_rankings(args.ranking) if args.ranking else {}
    docs = {}
    with (domain_dir / "documents.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            docs[item["doc_id"]] = item["content"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out.open("w", encoding="utf-8") as handle:
        for conversation in conversations:
            for turn in conversation["turns"]:
                turn_id = f"{conversation['id']}_turn_{turn['turn_id']}"
                passage_ids = (
                    turn["gold_doc_ids"]
                    if args.mode == "gold"
                    else rankings.get(turn_id, [])[:5]
                )
                if not passage_ids:
                    raise ValueError(f"No passages for {turn_id}")
                missing = [doc_id for doc_id in passage_ids if doc_id not in docs]
                if missing:
                    if args.mode != "gold" or not args.allow_missing_gold:
                        raise ValueError(f"Unknown passage IDs for {turn_id}: {missing[:5]}")
                    passage_ids = [doc_id for doc_id in passage_ids if doc_id in docs]
                    if not passage_ids:
                        raise ValueError(f"No available gold passages for {turn_id}")
                evidence = [
                    {
                        "doc_id": doc_id,
                        "content": docs[doc_id][: args.max_chars_per_doc],
                        "truncated": len(docs[doc_id]) > args.max_chars_per_doc,
                    }
                    for doc_id in passage_ids
                ]
                prompt = make_prompt(turn["conversation_history"], turn["query"], evidence)
                record = {
                    "turn_id": turn_id,
                    "mode": args.mode,
                    "domain": args.domain,
                    "split": args.split,
                    "passage_ids": passage_ids,
                    "missing_passage_ids": missing,
                    "evidence": evidence,
                    "prompt": prompt,
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
    print(f"Wrote {count} {args.mode} prompts to {args.out}")


if __name__ == "__main__":
    main()

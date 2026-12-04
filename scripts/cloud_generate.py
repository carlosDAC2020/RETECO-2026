"""Run the prepared RETECO 2b/2c prompts with Gemma 4 E4B in a HF GPU Job."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic


MODEL_ID = "google/gemma-4-E4B-it"
MODEL_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
MAX_OUTPUT_TOKENS = 256
BATCH_SIZE = 8
REMAINING_DOMAINS = (
    "biology", "earth_science", "economics", "hardware", "law",
    "medicalsciences", "politics", "psychology", "robotics",
    "sustainable_living",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    from vllm import LLM, SamplingParams, __version__ as vllm_version
    import torch

    label = os.environ["RETECO_RUN_LABEL"]
    scope = os.environ.get("RETECO_SCOPE", "drones")
    if scope not in ("drones", "remaining"):
        raise ValueError(f"Unknown scope: {scope}")
    missing_gold_policy = os.environ.get("RETECO_MISSING_GOLD_POLICY", "use_available")
    if missing_gold_policy not in ("use_available", "skip"):
        raise ValueError(f"Unknown missing gold policy: {missing_gold_policy}")
    max_model_len = int(os.environ.get("RETECO_MAX_MODEL_LEN", "8192"))
    domains = ("drones",) if scope == "drones" else REMAINING_DOMAINS
    inputs_dir = Path("/inputs")
    out_dir = Path("/output") / label
    out_dir.mkdir(parents=True, exist_ok=True)
    input_paths = {
        domain: {
            "2b": inputs_dir / f"{domain}_dev_gold.jsonl",
            "2c": inputs_dir / f"{domain}_dev_retrieved.jsonl",
        }
        for domain in domains
    }
    inputs = {}
    missing_gold_turns = []
    for domain in domains:
        inputs[domain] = {}
        for task, path in input_paths[domain].items():
            rows = read_jsonl(path)
            if len({row["turn_id"] for row in rows}) != len(rows):
                raise ValueError(f"Duplicate turn IDs in {domain}/{task}")
            if task == "2b":
                missing_gold_turns.extend(
                    f"{domain}/{row['turn_id']}" for row in rows
                    if row.get("missing_passage_ids")
                )
                if missing_gold_policy == "skip":
                    rows = [row for row in rows if not row.get("missing_passage_ids")]
            inputs[domain][task] = rows
    if scope == "drones" and any(len(inputs["drones"][task]) != 38 for task in ("2b", "2c")):
        raise ValueError("Expected 38 turns per task in drones/dev")
    if scope == "remaining":
        expected_2b = 817 if missing_gold_policy == "skip" else 820
        if sum(len(inputs[d]["2b"]) for d in domains) != expected_2b:
            raise ValueError("Unexpected number of 2b prompts")
        if sum(len(inputs[d]["2c"]) for d in domains) != 820:
            raise ValueError("Unexpected number of 2c prompts")

    manifest = {
        "run_label": label,
        "started_utc": utc_now(),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "image": "vllm/vllm-openai:gemma4",
        "vllm_version": vllm_version,
        "gpu": torch.cuda.get_device_name(0),
        "scope": scope,
        "domains": domains,
        "missing_gold_policy": missing_gold_policy,
        "missing_gold_turns": missing_gold_turns,
        "max_model_len": max_model_len,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "batch_size": BATCH_SIZE,
        "temperature": 0.0,
        "seed": 42,
        "enable_thinking": False,
        "inputs": {
            domain: {
                task: {"count": len(inputs[domain][task]), "sha256": sha256_file(path)}
                for task, path in input_paths[domain].items()
            }
            for domain in domains
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Loading {MODEL_ID}@{MODEL_REVISION} on {manifest['gpu']}", flush=True)

    llm = LLM(
        model=MODEL_ID,
        revision=MODEL_REVISION,
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.90,
        max_num_seqs=BATCH_SIZE,
        limit_mm_per_prompt={"image": 0, "audio": 0},
        enforce_eager=True,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS, seed=42)

    for domain in domains:
        domain_out = out_dir if scope == "drones" else out_dir / domain
        domain_out.mkdir(parents=True, exist_ok=True)
        for task, rows in inputs[domain].items():
            answers_path = domain_out / f"answers_{task}.jsonl"
            details_path = domain_out / f"details_{task}.jsonl"
            with answers_path.open("w", encoding="utf-8") as answers, details_path.open(
                "w", encoding="utf-8"
            ) as details:
                for offset in range(0, len(rows), BATCH_SIZE):
                    batch = rows[offset : offset + BATCH_SIZE]
                    messages = [[{"role": "user", "content": row["prompt"]}] for row in batch]
                    started = monotonic()
                    outputs = llm.chat(
                        messages,
                        sampling_params=sampling,
                        use_tqdm=False,
                        chat_template_kwargs={"enable_thinking": False},
                    )
                    elapsed = monotonic() - started
                    if len(outputs) != len(batch):
                        raise RuntimeError(f"Expected {len(batch)} outputs, got {len(outputs)}")
                    for row, output in zip(batch, outputs):
                        generated = output.outputs[0]
                        answer = generated.text.strip()
                        if not answer:
                            raise RuntimeError(f"Empty answer for {row['turn_id']}")
                        answers.write(
                            json.dumps({"turn_id": row["turn_id"], "answer": answer}, ensure_ascii=False)
                            + "\n"
                        )
                        details.write(
                            json.dumps(
                                {
                                    "turn_id": row["turn_id"],
                                    "passage_ids": row["passage_ids"],
                                    "missing_passage_ids": row.get("missing_passage_ids", []),
                                    "prompt_sha256": row["prompt_sha256"],
                                    "finish_reason": generated.finish_reason,
                                    "prompt_tokens": len(output.prompt_token_ids),
                                    "completion_tokens": len(generated.token_ids),
                                    "batch_elapsed_seconds": round(elapsed, 3),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    answers.flush()
                    details.flush()
                    print(
                        f"{domain}/{task}: {min(offset + BATCH_SIZE, len(rows))}/{len(rows)} "
                        f"answers in {elapsed:.1f}s",
                        flush=True,
                    )
    manifest["finished_utc"] = utc_now()
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Completed: {out_dir}", flush=True)


if __name__ == "__main__":
    main()

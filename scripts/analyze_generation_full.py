"""Audit all RECOR/dev generation outputs; lexical scores are diagnostic only."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from analyze_generation import lcs_f1, read_jsonl


def round_mean(values: list[float]) -> float:
    return round(mean(values), 4)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--remaining", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("/data/reteco_v1_1"))
    parser.add_argument("--out", type=Path, default=Path("runs/analysis/generation_full"))
    args = parser.parse_args()

    domains = ["drones", *json.loads((args.remaining / "manifest.json").read_text(encoding="utf-8"))["domains"]]
    if len(domains) != 11 or len(set(domains)) != 11:
        raise ValueError(f"Expected 11 distinct RECOR domains, got {domains}")
    rows = []
    per_domain = {}
    for domain in domains:
        source = args.data / "track2_recor" / domain / "benchmark_dev.json"
        conversations = json.loads(source.read_text(encoding="utf-8"))
        reference = {
            f"{conversation['id']}_turn_{turn['turn_id']}": turn
            for conversation in conversations
            for turn in conversation["turns"]
        }
        run_dir = args.pilot if domain == "drones" else args.remaining / domain
        answers = {
            task: {row["turn_id"]: row["answer"] for row in read_jsonl(run_dir / f"answers_{task}.jsonl")}
            for task in ("2b", "2c")
        }
        details = {
            task: {row["turn_id"]: row for row in read_jsonl(run_dir / f"details_{task}.jsonl")}
            for task in ("2b", "2c")
        }
        for task in ("2b", "2c"):
            if set(answers[task]) != set(reference) or set(details[task]) != set(reference):
                raise ValueError(f"Missing or extra IDs in {domain}/{task}")
            if any(not answer.strip() for answer in answers[task].values()):
                raise ValueError(f"Empty answer in {domain}/{task}")

        domain_rows = []
        for turn_id, item in reference.items():
            gold_ids = set(item["gold_doc_ids"])
            retrieved_ids = set(details["2c"][turn_id]["passage_ids"])
            domain_rows.append({
                "domain": domain,
                "turn_id": turn_id,
                "question": item["query"],
                "reference": item["answer"],
                "answer_2b": answers["2b"][turn_id],
                "answer_2c": answers["2c"][turn_id],
                "gold_passage_ids": " ".join(details["2b"][turn_id]["passage_ids"]),
                "missing_gold_passage_ids": " ".join(details["2b"][turn_id].get("missing_passage_ids", [])),
                "retrieved_passage_ids": " ".join(details["2c"][turn_id]["passage_ids"]),
                "gold_coverage_at_5": len(gold_ids & retrieved_ids) / len(gold_ids),
                "token_lcs_f1_2b": lcs_f1(item["answer"], answers["2b"][turn_id]),
                "token_lcs_f1_2c": lcs_f1(item["answer"], answers["2c"][turn_id]),
                "finish_reason_2b": details["2b"][turn_id]["finish_reason"],
                "finish_reason_2c": details["2c"][turn_id]["finish_reason"],
                "prompt_tokens_2b": details["2b"][turn_id]["prompt_tokens"],
                "prompt_tokens_2c": details["2c"][turn_id]["prompt_tokens"],
                "completion_tokens_2b": details["2b"][turn_id]["completion_tokens"],
                "completion_tokens_2c": details["2c"][turn_id]["completion_tokens"],
            })
        rows.extend(domain_rows)
        per_domain[domain] = {
            "turns": len(domain_rows),
            "retrieval_hit_at_5": round_mean([float(row["gold_coverage_at_5"] > 0) for row in domain_rows]),
            "average_gold_coverage_at_5": round_mean([row["gold_coverage_at_5"] for row in domain_rows]),
            "tasks": {
                task: {
                    "answers": len(domain_rows),
                    "average_token_lcs_f1": round_mean([row[f"token_lcs_f1_{task}"] for row in domain_rows]),
                    "average_answer_words": round(mean(len(row[f"answer_{task}"].split()) for row in domain_rows), 1),
                    "average_prompt_tokens": round(mean(row[f"prompt_tokens_{task}"] for row in domain_rows), 1),
                    "average_completion_tokens": round(mean(row[f"completion_tokens_{task}"] for row in domain_rows), 1),
                    "finish_reasons": dict(Counter(row[f"finish_reason_{task}"] for row in domain_rows)),
                }
                for task in ("2b", "2c")
            },
        }

    summary = {
        "pilot_run": args.pilot.name,
        "remaining_run": args.remaining.name,
        "domains": len(domains),
        "turns": len(rows),
        "answers_per_task": {task: len(rows) for task in ("2b", "2c")},
        "macro_retrieval_hit_at_5": round_mean([x["retrieval_hit_at_5"] for x in per_domain.values()]),
        "macro_gold_coverage_at_5": round_mean([x["average_gold_coverage_at_5"] for x in per_domain.values()]),
        "tasks": {
            task: {
                "macro_token_lcs_f1": round_mean([x["tasks"][task]["average_token_lcs_f1"] for x in per_domain.values()]),
                "micro_token_lcs_f1": round_mean([row[f"token_lcs_f1_{task}"] for row in rows]),
                "finish_reasons": dict(Counter(row[f"finish_reason_{task}"] for row in rows)),
            }
            for task in ("2b", "2c")
        },
        "incomplete_gold_turns": [f"{row['domain']}/{row['turn_id']}" for row in rows if row["missing_gold_passage_ids"]],
        "length_limited_answers": [
            f"{row['domain']}/{task}/{row['turn_id']}"
            for row in rows for task in ("2b", "2c") if row[f"finish_reason_{task}"] == "length"
        ],
        "per_domain": per_domain,
        "warning": "Token LCS F1 is a lexical diagnostic, not an official RETECO generation score.",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "turn_review.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Diagnóstico de generación RECOR/dev",
        "",
        f"**Cobertura:** {len(domains)} dominios, {len(rows)} turnos, {len(rows)} respuestas 2b y {len(rows)} respuestas 2c.",
        "",
        "| Dominio | Turnos | 2b LCS F1 | 2c LCS F1 | Hit@5 | Gold@5 | Cortadas |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for domain, result in per_domain.items():
        cut = sum(result["tasks"][task]["finish_reasons"].get("length", 0) for task in ("2b", "2c"))
        lines.append(f"| {domain} | {result['turns']} | {result['tasks']['2b']['average_token_lcs_f1']:.4f} | {result['tasks']['2c']['average_token_lcs_f1']:.4f} | {result['retrieval_hit_at_5']:.4f} | {result['average_gold_coverage_at_5']:.4f} | {cut} |")
    lines.extend([
        f"| **Macro** | — | **{summary['tasks']['2b']['macro_token_lcs_f1']:.4f}** | **{summary['tasks']['2c']['macro_token_lcs_f1']:.4f}** | **{summary['macro_retrieval_hit_at_5']:.4f}** | **{summary['macro_gold_coverage_at_5']:.4f}** | **{len(summary['length_limited_answers'])}** |",
        "",
        "LCS F1 compara tokens en subsecuencia con la respuesta de referencia; **no es la evaluación oficial de generación**. Hit@5 y Gold@5 miden presencia y cobertura de pasajes anotados entre los cinco primeros de BM25.",
        "",
        "## Incidencias",
        "",
        f"- {len(summary['incomplete_gold_turns'])} turnos de Política tienen un ID gold ausente del corpus; 2b usó los pasajes disponibles: {', '.join(summary['incomplete_gold_turns'])}.",
        f"- {len(summary['length_limited_answers'])} respuestas alcanzaron el límite de 256 tokens y pueden estar incompletas: {', '.join(summary['length_limited_answers'])}.",
        "- El juez de generación oficial y la prueba oculta no están disponibles localmente.",
        "",
        "El archivo `turn_review.csv` contiene referencias, respuestas, IDs de evidencia y diagnósticos por turno. `summary.json` contiene los totales y las métricas por dominio.",
    ])
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "per_domain"}, indent=2))


if __name__ == "__main__":
    main()

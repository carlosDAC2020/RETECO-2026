"""Audit task 1a inputs and prepare storage, without running experiments."""

import json
import tomllib
from datetime import datetime, timezone
from pathlib import Path


DOMAINS = (
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace",
)


def main() -> None:
    config_path = Path("experiments/task_1a/config.toml")
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    track = Path(config["dataset"]["data_dir"]) / config["dataset"]["track"]
    baseline = Path(config["storage"]["baseline_root"])
    required = ("documents.jsonl", "examples_train.jsonl", "examples_dev.jsonl", "qrels_train.txt", "qrels_dev.txt")
    missing = [str(track / d / name) for d in DOMAINS for name in required if not (track / d / name).is_file()]
    baseline_summary = baseline / "summary.json"
    if not baseline_summary.is_file():
        missing.append(str(baseline_summary))
    if missing:
        raise SystemExit("Archivos requeridos ausentes:\n" + "\n".join(missing))
    for domain in config["dataset"]["pilot_domains"]:
        if domain not in DOMAINS:
            raise SystemExit(f"Dominio piloto desconocido: {domain}")
    now = datetime.now(timezone.utc)
    output_root = Path(config["storage"]["output_root"])
    index_root = Path(config["storage"]["index_root"])
    for directory in (output_root / "audits", output_root / "runs", index_root):
        directory.mkdir(parents=True, exist_ok=True)
    report = {
        "created_utc": now.isoformat(),
        "config": str(config_path),
        "data_revision": config["dataset"]["revision"],
        "data_root": str(track),
        "domains_checked": list(DOMAINS),
        "required_files_per_domain": list(required),
        "baseline_summary": str(baseline_summary),
        "index_root": str(index_root),
        "output_root": str(output_root),
        "embedding": config["embedding"],
        "note": "Inventory only; no model access, indexing, retrieval or evaluation was performed.",
    }
    path = output_root / "audits" / f"inventory_{now.strftime('%Y%m%dT%H%M%S%fZ')}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"13 dominios y baseline verificados. Inventario: {path}")
    print(f"Índices: {index_root} | Resultados: {output_root}")


if __name__ == "__main__":
    main()

"""Build prospective training and support-exclusion evaluation manifests."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    config = json.loads((ROOT / "configs" / "pilot.json").read_text(encoding="utf-8"))
    out_dir = ROOT / "data" / "manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    training_rows = []
    evaluation_rows = []
    for system in config["systems"]:
        for model in config["models"]:
            for diversity in config["condition_diversity"]:
                repeats = config["samples_per_training_set"] // diversity
                for seed in config["seeds"]:
                    run_id = f"{system}__{model}__m{diversity}__s{seed}"
                    training_rows.append({
                        "run_id": run_id,
                        "system": system,
                        "model": model,
                        "distinct_conditions": diversity,
                        "samples_per_condition": repeats,
                        "total_samples": config["samples_per_training_set"],
                        "seed": seed,
                        "status": "planned",
                    })
                    for axis in config["evaluation_axes"][system]:
                        for shift in config["shift_levels"]:
                            evaluation_rows.append({
                                "run_id": run_id,
                                "axis": axis,
                                "support_distance": shift,
                                "split_intervention": "I4",
                                "status": "planned",
                            })
    _write_csv(out_dir / "training_runs.csv", training_rows)
    _write_csv(out_dir / "evaluation_grid.csv", evaluation_rows)
    print(f"wrote {len(training_rows)} training runs and {len(evaluation_rows)} evaluations")


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()


"""Aggregate per-distance evaluation summaries into one auditable curve."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--distances", type=float, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.inputs) != len(args.distances):
        parser.error("inputs and distances must have equal length")
    rows = []
    for path, distance in zip(args.inputs, args.distances):
        result = json.loads(path.read_text(encoding="utf-8"))
        rows.append({
            "support_distance": distance,
            "mean_relative_l2": result["mean_relative_l2"],
            "median_relative_l2": result["median_relative_l2"],
            "mean_normalized_physics_diagnostic": result["mean_normalized_physics_diagnostic"],
            "stable_fraction": result["stable_fraction"],
            "samples": result["samples"],
            "source": str(path),
        })
    baseline = rows[0]["mean_relative_l2"]
    for row in rows:
        row["mean_error_ratio_to_distance_zero"] = row["mean_relative_l2"] / baseline
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

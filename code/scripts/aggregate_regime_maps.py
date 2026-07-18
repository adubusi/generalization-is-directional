"""Aggregate regime maps across independent training seeds."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = defaultdict(list)
    for path in args.inputs:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (row["model"], int(row["diversity"]), float(row["support_distance"]))
                groups[key].append(row)
    output = []
    for (model, diversity, distance), rows in sorted(groups.items()):
        errors = np.array([float(r["mean_relative_l2"]) for r in rows])
        ratios = np.array([float(r["error_ratio_to_distance_zero"]) for r in rows])
        physics_key = ("mean_mass_violation" if "mean_mass_violation" in rows[0]
                       else "mean_physics_residual")
        physics = np.array([float(r[physics_key]) for r in rows])
        output.append({
            "model": model, "diversity": diversity, "support_distance": distance,
            "seeds": len(rows), "mean_relative_l2": float(errors.mean()),
            "sd_relative_l2": float(errors.std(ddof=1)) if len(errors) > 1 else 0.0,
            "mean_error_ratio": float(ratios.mean()),
            "sd_error_ratio": float(ratios.std(ddof=1)) if len(ratios) > 1 else 0.0,
            "mean_physics_diagnostic": float(physics.mean()),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for row in output:
        print(row)


if __name__ == "__main__":
    main()

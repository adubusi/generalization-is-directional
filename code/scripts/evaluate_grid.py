"""Evaluate the Burgers parameter-shift grid while loading each model once."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
from gpd.models import build_model  # noqa: E402
from gpd.physical_metrics import burgers_mass_violation, relative_l2_per_sample  # noqa: E402


DISTANCES = [(0.0, "0"), (0.25, "0p25"), (0.5, "0p5"), (1.0, "1p0"), (2.0, "2p0")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--models", nargs="+", default=["unet", "fno", "deeponet"],
                        choices=["unet", "fno", "deeponet"])
    parser.add_argument("--axis", default="parameter",
                        choices=["parameter", "initial_condition", "resolution"])
    parser.add_argument("--evaluation-seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    rows = []
    for model_name in args.models:
        for diversity in (4, 8, 16):
            checkpoint_path = ROOT / "results" / f"burgers_{model_name}_m{diversity}_s{args.seed}.pt"
            checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
            model = build_model(checkpoint["model"], tuple(checkpoint["input_shape"]),
                                checkpoint["width"], checkpoint["modes"])
            model.load_state_dict(checkpoint["model_state"])
            model.to(args.device).eval()
            combination = []
            for distance, label in DISTANCES:
                data_path = (ROOT / "data" / "generated" /
                             f"burgers_{args.axis}_d{label}_s{args.evaluation_seed}.npz")
                blob = np.load(data_path)
                inputs = blob["input"].astype(np.float32)
                targets = blob["target"].astype(np.float32)
                with torch.no_grad():
                    xb = torch.from_numpy(inputs).to(args.device)
                    prediction = (model(xb, output_shape=targets.shape[2:])
                                  if model_name == "deeponet" else model(xb)).cpu().numpy()
                errors = relative_l2_per_sample(prediction, targets)
                physics = burgers_mass_violation(inputs, prediction)
                row = {
                    "model": model_name, "diversity": diversity, "seed": args.seed,
                    "support_distance": distance, "samples": len(errors),
                    "mean_relative_l2": float(np.mean(errors)),
                    "median_relative_l2": float(np.median(errors)),
                    "mean_mass_violation": float(np.mean(physics)),
                    "stable_fraction": float(np.mean(np.all(np.isfinite(prediction), axis=(1, 2)))),
                }
                combination.append(row)
            baseline = combination[0]["mean_relative_l2"]
            for row in combination:
                row["error_ratio_to_distance_zero"] = row["mean_relative_l2"] / baseline
                rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

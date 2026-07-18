"""Evaluate one expansion-system seed grid while loading each checkpoint once."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
from gpd.models import build_model  # noqa: E402
from gpd.physical_metrics import (  # noqa: E402
    poisson_normalized_residual,
    relative_l2_per_sample,
    wave_mean_violation,
)


DISTANCES = [(0.0, "0"), (0.25, "0p25"), (0.5, "0p5"), (1.0, "1p0"), (2.0, "2p0")]
AXES = {
    "poisson_geometry_2d": ["parameter", "geometry", "resolution"],
    "wave_1d": ["parameter", "initial_condition", "resolution"],
}
DIAGNOSTICS = {
    "poisson_geometry_2d": poisson_normalized_residual,
    "wave_1d": wave_mean_violation,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=list(AXES), required=True)
    parser.add_argument("--axis", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--evaluation-seed", type=int, default=1000)
    parser.add_argument("--models", nargs="+", default=["unet", "fno", "deeponet"])
    parser.add_argument("--diversities", nargs="+", type=int, default=[4, 8, 16])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.axis not in AXES[args.system]:
        parser.error(f"axis {args.axis!r} is not declared for {args.system}")
    short = "poisson" if args.system == "poisson_geometry_2d" else "wave"
    rows = []
    for model_name in args.models:
        for diversity in args.diversities:
            checkpoint_path = (ROOT / "results" / "expansion" / "checkpoints" /
                               f"{short}_{model_name}_m{diversity}_s{args.seed}.pt")
            checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
            model = build_model(checkpoint["model"], tuple(checkpoint["input_shape"]),
                                checkpoint["width"], checkpoint["modes"])
            model.load_state_dict(checkpoint["model_state"])
            model.to(args.device).eval()
            combination = []
            for distance, label in DISTANCES:
                data_path = (ROOT / "data" / "expansion" / short /
                             f"eval_{args.axis}_d{label}_s{args.evaluation_seed}.npz")
                blob = np.load(data_path)
                inputs = blob["input"].astype(np.float32)
                targets = blob["target"].astype(np.float32)
                predictions = []
                with torch.no_grad():
                    for start in range(0, len(inputs), 32):
                        xb = torch.from_numpy(inputs[start:start + 32]).to(args.device)
                        pred = (model(xb, output_shape=targets.shape[2:])
                                if model_name == "deeponet" else model(xb))
                        predictions.append(pred.cpu().numpy())
                prediction = np.concatenate(predictions)
                errors = relative_l2_per_sample(prediction, targets)
                physics = DIAGNOSTICS[args.system](inputs, prediction)
                stable_axes = tuple(range(1, prediction.ndim))
                combination.append({
                    "system": args.system, "axis": args.axis, "model": model_name,
                    "diversity": diversity, "seed": args.seed,
                    "support_distance": distance, "samples": len(errors),
                    "mean_relative_l2": float(np.mean(errors)),
                    "median_relative_l2": float(np.median(errors)),
                    "mean_physics_residual": float(np.mean(physics)),
                    "stable_fraction": float(np.mean(np.all(np.isfinite(prediction), axis=stable_axes))),
                })
            baseline = combination[0]["mean_relative_l2"]
            for row in combination:
                row["error_ratio_to_distance_zero"] = row["mean_relative_l2"] / baseline
                rows.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {args.output}", flush=True)


if __name__ == "__main__":
    main()

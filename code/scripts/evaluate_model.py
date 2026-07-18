"""Evaluate a retained checkpoint on one support-aware dataset."""

from __future__ import annotations

import argparse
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
from gpd.physical_metrics import (  # noqa: E402
    burgers_mass_violation,
    darcy_normalized_residual,
    poisson_normalized_residual,
    relative_l2_per_sample,
    wave_mean_violation,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--system", choices=[
        "burgers_1d", "darcy_2d", "poisson_geometry_2d", "wave_1d"
    ], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = build_model(checkpoint["model"], tuple(checkpoint["input_shape"]),
                        checkpoint["width"], checkpoint["modes"],
                        out_channels=checkpoint.get("out_channels", 1))
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device).eval()
    blob = np.load(args.data)
    inputs = blob["input"].astype(np.float32)
    targets = blob["target"].astype(np.float32)
    predictions = []
    with torch.no_grad():
        for start in range(0, len(inputs), args.batch_size):
            xb = torch.from_numpy(inputs[start:start + args.batch_size]).to(args.device)
            if checkpoint["model"] == "deeponet":
                pred = model(xb, output_shape=targets.shape[2:])
            else:
                pred = model(xb)
            predictions.append(pred.cpu().numpy())
    prediction = np.concatenate(predictions)
    errors = relative_l2_per_sample(prediction, targets)
    diagnostics = {
        "burgers_1d": burgers_mass_violation,
        "darcy_2d": darcy_normalized_residual,
        "poisson_geometry_2d": poisson_normalized_residual,
        "wave_1d": wave_mean_violation,
    }
    physics = diagnostics[args.system](inputs, prediction)
    stable = np.all(np.isfinite(prediction), axis=tuple(range(1, prediction.ndim)))
    records = [
        {"sample_index": i, "relative_l2": float(errors[i]),
         "normalized_physics_diagnostic": float(physics[i]), "stable": bool(stable[i])}
        for i in range(len(errors))
    ]
    summary = {
        "checkpoint": str(args.checkpoint), "data": str(args.data),
        "system": args.system, "model": checkpoint["model"], "seed": checkpoint["seed"],
        "samples": len(errors), "mean_relative_l2": float(np.mean(errors)),
        "median_relative_l2": float(np.median(errors)),
        "mean_normalized_physics_diagnostic": float(np.mean(physics)),
        "stable_fraction": float(np.mean(stable)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

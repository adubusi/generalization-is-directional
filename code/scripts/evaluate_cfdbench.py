"""Case-balanced evaluation and incompressibility diagnostics for CFDBench."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
sys.path.insert(0, str(ROOT / "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from gpd.models import build_model  # noqa: E402


def relative_l2(prediction, target):
    numerator = np.linalg.norm((prediction - target).reshape(len(target), -1), axis=1)
    denominator = np.linalg.norm(target.reshape(len(target), -1), axis=1)
    return numerator / np.maximum(denominator, 1e-12)


def normalized_divergence(velocity):
    u, v = velocity[:, 0], velocity[:, 1]
    du_dx = (u[:, 2:, 1:-1] - u[:, :-2, 1:-1]) * 0.5
    dv_dy = (v[:, 1:-1, 2:] - v[:, 1:-1, :-2]) * 0.5
    divergence = du_dx + dv_dy
    gradient_scale = np.sqrt(du_dx ** 2 + dv_dy ** 2).reshape(len(velocity), -1)
    return (np.sqrt(np.mean(divergence.reshape(len(velocity), -1) ** 2, axis=1)) /
            np.maximum(np.sqrt(np.mean(gradient_scale ** 2, axis=1)), 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = build_model(
        checkpoint["model"], tuple(checkpoint["input_shape"]), checkpoint["width"],
        checkpoint["modes"], out_channels=checkpoint["out_channels"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device).eval()
    blob = np.load(args.data)
    inputs, targets = blob["input"], blob["target"]
    metadata = [json.loads(line) for line in args.records.read_text(encoding="utf-8").splitlines()]
    if len(metadata) != len(targets):
        raise ValueError("record and tensor counts differ")
    predictions = []
    with torch.no_grad():
        for start in range(0, len(inputs), args.batch_size):
            xb = torch.from_numpy(inputs[start:start + args.batch_size]).to(args.device)
            predictions.append(model(xb).cpu().numpy())
    prediction = np.concatenate(predictions)
    errors = relative_l2(prediction, targets)
    divergence = normalized_divergence(prediction)
    stable = np.isfinite(prediction).all(axis=(1, 2, 3))

    grouped = defaultdict(list)
    for index, record in enumerate(metadata):
        grouped[record["case_uid"]].append(index)
    case_rows = []
    for case_uid, indices in grouped.items():
        first = metadata[indices[0]]
        case_rows.append({
            "case_uid": case_uid,
            "subset": first["subset"],
            "support_coordinate": first["support_coordinate"],
            "support_distance": first["support_distance"],
            "frames": len(indices),
            "mean_relative_l2": float(np.mean(errors[indices])),
            "mean_normalized_divergence": float(np.mean(divergence[indices])),
            "stable": bool(np.all(stable[indices])),
        })
    summary = {
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "model": checkpoint["model"],
        "seed": checkpoint["seed"],
        "cases": len(case_rows),
        "samples": len(targets),
        "case_balanced_mean_relative_l2": float(np.mean([
            row["mean_relative_l2"] for row in case_rows
        ])),
        "case_balanced_mean_normalized_divergence": float(np.mean([
            row["mean_normalized_divergence"] for row in case_rows
        ])),
        "stable_case_fraction": float(np.mean([row["stable"] for row in case_rows])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in case_rows), encoding="utf-8"
    )
    args.output.with_suffix(".json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Evaluate a frozen CFDBench checkpoint by 10-step autoregressive rollout."""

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


def relative_l2(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    numerator = np.linalg.norm((prediction - target).reshape(len(target), -1), axis=1)
    denominator = np.linalg.norm(target.reshape(len(target), -1), axis=1)
    return numerator / np.maximum(denominator, 1e-12)


def normalized_divergence(velocity: np.ndarray) -> np.ndarray:
    u, v = velocity[:, 0], velocity[:, 1]
    du_dx = (u[:, 2:, 1:-1] - u[:, :-2, 1:-1]) * 0.5
    dv_dy = (v[:, 1:-1, 2:] - v[:, 1:-1, :-2]) * 0.5
    divergence = du_dx + dv_dy
    scale = np.sqrt(du_dx ** 2 + dv_dy ** 2).reshape(len(velocity), -1)
    return (np.sqrt(np.mean(divergence.reshape(len(velocity), -1) ** 2, axis=1)) /
            np.maximum(np.sqrt(np.mean(scale ** 2, axis=1)), 1e-12))


def dynamic_end_frame(u: np.ndarray, v: np.ndarray, lid_speed: float,
                      threshold: float) -> int:
    """Last target frame before the first steady-state pair is excluded."""
    speed = np.sqrt((u / lid_speed) ** 2 + (v / lid_speed) ** 2)
    candidates = []
    for index in range(len(speed) - 1):
        if np.mean(np.abs(speed[index + 1] - speed[index])) < threshold:
            break
        candidates.append(index)
    return (candidates[-1] + 1) if candidates else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--stable-state-diff", type=float, default=0.001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.horizon < 1:
        parser.error("--horizon must be positive")

    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model = build_model(
        checkpoint["model"], tuple(checkpoint["input_shape"]), checkpoint["width"],
        checkpoint["modes"], out_channels=checkpoint["out_channels"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device).eval()

    blob = np.load(args.data)
    inputs = blob["input"]
    metadata = [json.loads(line) for line in args.records.read_text(encoding="utf-8").splitlines()]
    if len(metadata) != len(inputs):
        raise ValueError("record and tensor counts differ")
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(metadata):
        grouped[record["case_uid"]].append(index)

    case_rows, excluded = [], []
    with torch.no_grad():
        for case_uid, record_indices in grouped.items():
            raw_path = args.raw_root / case_uid
            params = json.loads((raw_path / "case.json").read_text(encoding="utf-8"))
            lid_speed = float(params["vel_top"])
            u = np.load(raw_path / "u.npy", mmap_mode="r")
            v = np.load(raw_path / "v.npy", mmap_mode="r")
            end_frame = dynamic_end_frame(u, v, lid_speed, args.stable_state_diff)
            eligible = [index for index in record_indices
                        if int(metadata[index]["frame_index"]) + args.horizon <= end_frame]
            if not eligible:
                excluded.append(case_uid)
                continue
            starts = np.array([int(metadata[index]["frame_index"]) for index in eligible])
            current = torch.from_numpy(inputs[eligible]).to(args.device)
            static = current[:, 2:].clone()
            first = metadata[eligible[0]]
            for horizon in range(1, args.horizon + 1):
                prediction_t = model(current)
                prediction = prediction_t.cpu().numpy()
                target = np.stack([
                    np.stack([u[start + horizon] / lid_speed,
                              v[start + horizon] / lid_speed], axis=0)
                    for start in starts
                ]).astype(np.float32)
                finite = np.isfinite(prediction).all(axis=(1, 2, 3))
                errors = relative_l2(prediction, target)
                divergence = normalized_divergence(prediction)
                case_rows.append({
                    "case_uid": case_uid,
                    "subset": first["subset"],
                    "support_coordinate": first["support_coordinate"],
                    "support_distance": first["support_distance"],
                    "horizon": horizon,
                    "time_seconds": 0.1 * horizon,
                    "starts": len(eligible),
                    "mean_relative_l2": float(np.mean(errors)),
                    "mean_normalized_divergence": float(np.mean(divergence)),
                    "stable": bool(np.all(finite)),
                })
                current = torch.cat([prediction_t, static], dim=1)

    horizon_rows = []
    if not case_rows:
        raise RuntimeError(
            f"no test case has a prepared start with {args.horizon} consecutive targets"
        )
    for horizon in range(1, args.horizon + 1):
        rows = [row for row in case_rows if row["horizon"] == horizon]
        horizon_rows.append({
            "horizon": horizon,
            "time_seconds": 0.1 * horizon,
            "cases": len(rows),
            "starts": int(sum(row["starts"] for row in rows)),
            "case_balanced_mean_relative_l2": float(np.mean([
                row["mean_relative_l2"] for row in rows
            ])),
            "case_balanced_mean_normalized_divergence": float(np.mean([
                row["mean_normalized_divergence"] for row in rows
            ])),
            "stable_case_fraction": float(np.mean([row["stable"] for row in rows])),
        })
    summary = {
        "checkpoint": str(args.checkpoint),
        "data": str(args.data),
        "raw_root": str(args.raw_root),
        "model": checkpoint["model"],
        "seed": checkpoint["seed"],
        "max_horizon": args.horizon,
        "delta_time_seconds": 0.1,
        "common_start_cohort": True,
        "total_test_cases": len(grouped),
        "eligible_cases": horizon_rows[0]["cases"],
        "eligible_case_fraction": horizon_rows[0]["cases"] / len(grouped),
        "total_prepared_test_starts": len(metadata),
        "eligible_common_starts": horizon_rows[0]["starts"],
        "eligible_start_fraction": horizon_rows[0]["starts"] / len(metadata),
        "excluded_short_cases": excluded,
        "horizons": horizon_rows,
        "horizon_10_over_1_error": (
            horizon_rows[-1]["case_balanced_mean_relative_l2"] /
            max(horizon_rows[0]["case_balanced_mean_relative_l2"], 1e-12)
        ),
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

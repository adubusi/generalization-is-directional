"""Evaluate Wave support-width models on common absolute test grids."""

from __future__ import annotations

import csv
from collections import defaultdict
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
from gpd.physical_metrics import relative_l2_per_sample, wave_mean_violation  # noqa: E402


def label(value) -> str:
    return str(value).replace(".", "p")


def evaluate_model(model, inputs, targets, device):
    predictions = []
    with torch.no_grad():
        for start in range(0, len(inputs), 32):
            predictions.append(model(torch.from_numpy(inputs[start:start+32]).to(device)).cpu().numpy())
    prediction = np.concatenate(predictions)
    errors = relative_l2_per_sample(prediction, targets)
    physics = wave_mean_violation(inputs, prediction)
    return float(errors.mean()), float(np.median(errors)), float(physics.mean()), float(np.isfinite(prediction).all())


def main():
    cfg = json.loads((ROOT / "configs" / "wave_support_width.json").read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_dir = ROOT / "results" / "support_width" / "checkpoints"
    eval_dir = ROOT / "data" / "support_width" / "evaluation"
    rows = []
    experiments = []
    for item in cfg["speed_supports"]:
        experiments.append(("speed", f"speed_{item['key']}", item["key"], item["lower"], item["upper"],
                            cfg["evaluation_speeds"]))
    for cutoff in cfg["spectral_cutoffs"]:
        experiments.append(("cutoff", f"cutoff_k{cutoff}", f"k{cutoff}", 1, cutoff,
                            cfg["evaluation_cutoffs"]))
    for kind, variant, train_key, lower, upper, tests in experiments:
        for model_name in cfg["models"]:
            for seed in cfg["seeds"]:
                checkpoint = torch.load(checkpoint_dir / f"{variant}_{model_name}_s{seed}.pt",
                                        map_location=device, weights_only=False)
                model = build_model(checkpoint["model"], tuple(checkpoint["input_shape"]),
                                    checkpoint["width"], checkpoint["modes"])
                model.load_state_dict(checkpoint["model_state"])
                model.to(device).eval()
                for test in tests:
                    path = eval_dir / (f"speed_c{label(test)}.npz" if kind == "speed"
                                       else f"cutoff_k{test}.npz")
                    blob = np.load(path)
                    inputs = blob["input"].astype(np.float32)
                    targets = blob["target"].astype(np.float32)
                    mean_error, median_error, physics, stable = evaluate_model(
                        model, inputs, targets, device
                    )
                    rows.append({
                        "experiment": kind, "train_key": train_key,
                        "train_support_lower": lower, "train_support_upper": upper,
                        "model": model_name, "seed": seed, "test_value": test,
                        "mean_relative_l2": mean_error, "median_relative_l2": median_error,
                        "mean_physics_diagnostic": physics, "stable_fraction": stable,
                    })
    out = ROOT / "results" / "support_width"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "seed_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["experiment"], row["train_key"], row["train_support_lower"],
                row["train_support_upper"], row["model"], row["test_value"])].append(row)
    aggregate = []
    for key, values in sorted(groups.items(), key=lambda item: tuple(map(str, item[0]))):
        errors = np.array([row["mean_relative_l2"] for row in values])
        physics = np.array([row["mean_physics_diagnostic"] for row in values])
        aggregate.append({
            "experiment": key[0], "train_key": key[1],
            "train_support_lower": key[2], "train_support_upper": key[3],
            "model": key[4], "test_value": key[5], "seeds": len(values),
            "mean_relative_l2": float(errors.mean()),
            "sd_relative_l2": float(errors.std(ddof=1)),
            "mean_physics_diagnostic": float(physics.mean()),
            "minimum_stable_fraction": min(row["stable_fraction"] for row in values),
        })
    with (out / "aggregate_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
        writer.writeheader(); writer.writerows(aggregate)
    print(f"wrote {len(rows)} seed rows and {len(aggregate)} aggregate rows")


if __name__ == "__main__":
    main()

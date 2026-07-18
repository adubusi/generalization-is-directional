"""Resumable data and training runner for the Wave support-width intervention."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
sys.path.insert(0, str(ROOT / "src"))
from gpd.datasets import generate_directional_training_dataset, save_dataset  # noqa: E402
from gpd.physics.wave import random_wave_initial_condition, simulate_wave  # noqa: E402


def config():
    return json.loads((ROOT / "configs" / "wave_support_width.json").read_text(encoding="utf-8"))


def base_support():
    return json.loads((ROOT / "configs" / "supports.json").read_text(encoding="utf-8"))["wave_1d"]


def label(value) -> str:
    return str(value).replace(".", "p")


def complete(prefix: Path) -> bool:
    return all(prefix.with_suffix(s).exists()
               for s in (".npz", ".jsonl", ".summary.json", ".sha256.json"))


def run(command: list[str]):
    print("RUN", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def evaluation_dataset(test_kind: str, value: float | int, cfg: dict, support: dict):
    n = int(support["train_resolution"])
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    rng = np.random.default_rng(cfg["evaluation_seed"])
    xs, ys, records = [], [], []
    for _ in range(cfg["evaluation_samples"]):
        sample_seed = int(rng.integers(0, 2**31 - 1))
        speed = float(value) if test_kind == "speed" else float(cfg["fixed_wave_speed"])
        max_mode = int(value) if test_kind == "cutoff" else int(support["ic_train_max_mode"])
        initial = random_wave_initial_condition(
            x, sample_seed, max_mode=max_mode,
            spectral_decay=float(cfg["fixed_spectral_decay"]),
        )
        final = simulate_wave(initial, speed, float(support["final_time"]))
        xs.append(np.stack([initial, np.full(n, speed)], axis=0))
        ys.append(final[None, :])
        records.append({
            "sample_seed": sample_seed, "test_kind": test_kind,
            "test_value": float(value), "wave_speed": speed,
            "spectral_decay": float(cfg["fixed_spectral_decay"]),
            "max_mode": max_mode, "resolution": n,
        })
    arrays = {"input": np.asarray(xs, np.float32), "target": np.asarray(ys, np.float32)}
    summary = {
        "system": "wave_1d", "kind": "support_width_evaluation",
        "test_kind": test_kind, "test_value": float(value),
        "samples": cfg["evaluation_samples"], "seed": cfg["evaluation_seed"],
        "fixed_wave_speed": cfg["fixed_wave_speed"],
        "fixed_spectral_decay": cfg["fixed_spectral_decay"],
    }
    return arrays, records, summary


def data_stage():
    cfg, support = config(), base_support()
    train_dir = ROOT / "data" / "support_width" / "training"
    eval_dir = ROOT / "data" / "support_width" / "evaluation"
    for item in cfg["speed_supports"]:
        modified = copy.deepcopy(support)
        modified["wave_speed_support"] = [item["lower"], item["upper"]]
        modified["ic_spectral_decay_support"] = [1.999, 2.001]
        for seed in cfg["seeds"]:
            prefix = train_dir / f"speed_{item['key']}_s{seed}"
            if complete(prefix): continue
            arrays, records, summary = generate_directional_training_dataset(
                "wave_1d", modified, "parameter", cfg["distinct_conditions"],
                cfg["total_samples"], seed,
            )
            summary["intervention"] = "speed_support_width"
            summary["declared_speed_support"] = [item["lower"], item["upper"]]
            save_dataset(prefix, arrays, records, summary)
            print(f"wrote {prefix}", flush=True)
    for cutoff in cfg["spectral_cutoffs"]:
        modified = copy.deepcopy(support)
        modified["ic_train_max_mode"] = int(cutoff)
        for seed in cfg["seeds"]:
            prefix = train_dir / f"cutoff_k{cutoff}_s{seed}"
            if complete(prefix): continue
            arrays, records, summary = generate_directional_training_dataset(
                "wave_1d", modified, "initial_condition", cfg["distinct_conditions"],
                cfg["total_samples"], seed,
            )
            summary["intervention"] = "spectral_cutoff_width"
            summary["declared_max_mode"] = int(cutoff)
            save_dataset(prefix, arrays, records, summary)
            print(f"wrote {prefix}", flush=True)
    for speed in cfg["evaluation_speeds"]:
        prefix = eval_dir / f"speed_c{label(speed)}"
        if not complete(prefix):
            save_dataset(prefix, *evaluation_dataset("speed", speed, cfg, support))
    for cutoff in cfg["evaluation_cutoffs"]:
        prefix = eval_dir / f"cutoff_k{cutoff}"
        if not complete(prefix):
            save_dataset(prefix, *evaluation_dataset("cutoff", cutoff, cfg, support))


def train_stage():
    cfg = config(); profile = cfg["training_profile"]
    checkpoint_dir = ROOT / "results" / "support_width" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    variants = ([f"speed_{item['key']}" for item in cfg["speed_supports"]]
                + [f"cutoff_k{k}" for k in cfg["spectral_cutoffs"]])
    total = len(variants) * len(cfg["seeds"]) * len(cfg["models"])
    done = 0
    for variant in variants:
        for seed in cfg["seeds"]:
            data = ROOT / "data" / "support_width" / "training" / f"{variant}_s{seed}.npz"
            for model in cfg["models"]:
                prefix = checkpoint_dir / f"{variant}_{model}_s{seed}"
                if prefix.with_suffix(".pt").exists() and prefix.with_suffix(".json").exists():
                    done += 1; continue
                print(f"PROGRESS {done+1}/{total}", flush=True)
                run([str(PYTHON), "scripts/train_model.py", "--data", str(data),
                     "--model", model, "--seed", str(seed),
                     "--epochs", str(profile["epochs"]), "--batch-size", str(profile["batch_size"]),
                     "--learning-rate", str(profile["learning_rate"]),
                     "--width", str(profile["width"]), "--modes", str(profile["fno_modes"]),
                     "--min-epochs", str(profile["min_epochs"]),
                     "--patience", str(profile["patience"]), "--output", str(prefix)])
                done += 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["data", "train", "all"], default="all")
    args = parser.parse_args()
    if args.stage in {"data", "all"}: data_stage()
    if args.stage in {"train", "all"}: train_stage()
    print("SUPPORT-WIDTH STAGE COMPLETE", flush=True)


if __name__ == "__main__":
    main()

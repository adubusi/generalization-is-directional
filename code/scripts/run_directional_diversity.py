"""Resumable runner for axis-aligned parameter/spectrum/geometry diversity tests."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
FAMILIES = {
    "wave_1d": {
        "short": "wave", "training": {"speed": "parameter", "spectrum": "initial_condition"},
        "evaluation": ["parameter", "initial_condition", "resolution"],
    },
    "poisson_geometry_2d": {
        "short": "poisson", "training": {"reaction": "parameter", "geometry": "geometry"},
        "evaluation": ["parameter", "geometry", "resolution"],
    },
}
DISTANCES = [(0.0, "0"), (0.25, "0p25"), (0.5, "0p5"), (1.0, "1p0"), (2.0, "2p0")]


def run(command: list[str]) -> None:
    print("RUN", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def complete_dataset(prefix: Path) -> bool:
    return all(prefix.with_suffix(s).exists()
               for s in (".npz", ".jsonl", ".summary.json", ".sha256.json"))


def data_stage(systems: list[str]) -> None:
    for system in systems:
        spec = FAMILIES[system]
        for label, axis in spec["training"].items():
            for diversity in (4, 8, 16):
                for seed in (0, 1, 2):
                    prefix = (ROOT / "data" / "directional" / "training" / spec["short"] /
                              f"{label}_m{diversity}_s{seed}")
                    if not complete_dataset(prefix):
                        run([str(PYTHON), "scripts/generate_dataset.py", "--system", system,
                             "--kind", "train", "--training-axis", axis,
                             "--diversity", str(diversity), "--samples", "96",
                             "--seed", str(seed), "--output", str(prefix)])
        for axis in spec["evaluation"]:
            for distance, distance_label in DISTANCES:
                prefix = (ROOT / "data" / "directional" / "evaluation" / spec["short"] /
                          f"eval_{axis}_d{distance_label}_s2000")
                if not complete_dataset(prefix):
                    run([str(PYTHON), "scripts/generate_dataset.py", "--system", system,
                         "--kind", "evaluation", "--axis", axis, "--distance", str(distance),
                         "--samples", "12", "--seed", "2000", "--controlled-nuisance",
                         "--output", str(prefix)])


def train_stage(systems: list[str]) -> None:
    output = ROOT / "results" / "directional" / "checkpoints"
    output.mkdir(parents=True, exist_ok=True)
    total = len(systems) * 2 * 3 * 3 * 2
    completed = 0
    started = time.time()
    for system in systems:
        spec = FAMILIES[system]
        for label in spec["training"]:
            for diversity in (4, 8, 16):
                for seed in (0, 1, 2):
                    data = (ROOT / "data" / "directional" / "training" / spec["short"] /
                            f"{label}_m{diversity}_s{seed}.npz")
                    for model in ("unet", "fno"):
                        prefix = output / f"{spec['short']}_{label}_{model}_m{diversity}_s{seed}"
                        if prefix.with_suffix(".pt").exists() and prefix.with_suffix(".json").exists():
                            completed += 1; continue
                        print(f"PROGRESS {completed+1}/{total} elapsed={time.time()-started:.1f}s", flush=True)
                        run([str(PYTHON), "scripts/train_model.py", "--data", str(data),
                             "--model", model, "--seed", str(seed), "--epochs", "100",
                             "--batch-size", "16", "--learning-rate", "0.001",
                             "--width", "24", "--modes", "10", "--min-epochs", "50",
                             "--patience", "50", "--output", str(prefix)])
                        completed += 1


def evaluate_stage(systems: list[str]) -> None:
    seed_dir = ROOT / "results" / "directional" / "seed_maps"
    regime_dir = ROOT / "results" / "directional" / "regime_maps"
    seed_dir.mkdir(parents=True, exist_ok=True); regime_dir.mkdir(parents=True, exist_ok=True)
    for system in systems:
        spec = FAMILIES[system]
        for train_label in spec["training"]:
            for eval_axis in spec["evaluation"]:
                paths = []
                for seed in (0, 1, 2):
                    path = seed_dir / f"{spec['short']}_{train_label}_to_{eval_axis}_s{seed}.csv"
                    paths.append(path)
                    if not path.exists():
                        run([str(PYTHON), "scripts/evaluate_directional_grid.py",
                             "--system", system, "--training-axis", train_label,
                             "--axis", eval_axis, "--seed", str(seed), "--output", str(path)])
                aggregate = regime_dir / f"{spec['short']}_{train_label}_to_{eval_axis}_3seed.csv"
                run([str(PYTHON), "scripts/aggregate_regime_maps.py", "--inputs",
                     *[str(path) for path in paths], "--output", str(aggregate)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["data", "train", "evaluate", "all"], default="all")
    parser.add_argument("--systems", nargs="+", choices=list(FAMILIES), default=list(FAMILIES))
    args = parser.parse_args()
    if args.stage in {"data", "all"}: data_stage(args.systems)
    if args.stage in {"train", "all"}: train_stage(args.systems)
    if args.stage in {"evaluate", "all"}: evaluate_stage(args.systems)
    print("DIRECTIONAL STAGE COMPLETE", flush=True)


if __name__ == "__main__":
    main()

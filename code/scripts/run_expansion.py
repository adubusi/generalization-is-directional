"""Resumable runner for the complete two-system expansion experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(sys.executable)
SYSTEMS = {
    "poisson_geometry_2d": {"short": "poisson", "axes": ["parameter", "geometry", "resolution"]},
    "wave_1d": {"short": "wave", "axes": ["parameter", "initial_condition", "resolution"]},
}
DISTANCES = [(0.0, "0"), (0.25, "0p25"), (0.5, "0p5"), (1.0, "1p0"), (2.0, "2p0")]
MODELS = {
    "unet": {"width": 24, "modes": 10},
    "fno": {"width": 24, "modes": 10},
    "deeponet": {"width": 24, "modes": 10},
}


def run(command: list[str]) -> None:
    print("RUN", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def complete_dataset(prefix: Path) -> bool:
    return all(prefix.with_suffix(suffix).exists()
               for suffix in (".npz", ".jsonl", ".summary.json", ".sha256.json"))


def generate_data(systems: list[str]) -> None:
    for system in systems:
        short = SYSTEMS[system]["short"]
        directory = ROOT / "data" / "expansion" / short
        for diversity in (4, 8, 16):
            for seed in (0, 1, 2):
                prefix = directory / f"train_m{diversity}_s{seed}"
                if complete_dataset(prefix):
                    continue
                run([str(PYTHON), "scripts/generate_dataset.py", "--system", system,
                     "--kind", "train", "--diversity", str(diversity), "--samples", "96",
                     "--seed", str(seed), "--output", str(prefix)])
        for axis in SYSTEMS[system]["axes"]:
            for distance, label in DISTANCES:
                prefix = directory / f"eval_{axis}_d{label}_s1000"
                if complete_dataset(prefix):
                    continue
                run([str(PYTHON), "scripts/generate_dataset.py", "--system", system,
                     "--kind", "evaluation", "--axis", axis, "--distance", str(distance),
                     "--samples", "12", "--seed", "1000", "--output", str(prefix)])


def train(systems: list[str], models: list[str], epochs: int) -> None:
    out_dir = ROOT / "results" / "expansion" / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(systems) * len(models) * 3 * 3
    finished = 0
    started = time.time()
    for system in systems:
        short = SYSTEMS[system]["short"]
        for diversity in (4, 8, 16):
            for seed in (0, 1, 2):
                data = ROOT / "data" / "expansion" / short / f"train_m{diversity}_s{seed}.npz"
                for model in models:
                    prefix = out_dir / f"{short}_{model}_m{diversity}_s{seed}"
                    if prefix.with_suffix(".pt").exists() and prefix.with_suffix(".json").exists():
                        finished += 1
                        continue
                    profile = MODELS[model]
                    print(f"PROGRESS train {finished + 1}/{total} elapsed={time.time()-started:.1f}s", flush=True)
                    run([str(PYTHON), "scripts/train_model.py", "--data", str(data),
                         "--model", model, "--seed", str(seed), "--epochs", str(epochs),
                         "--batch-size", "16", "--learning-rate", "0.001",
                         "--width", str(profile["width"]), "--modes", str(profile["modes"]),
                         "--min-epochs", str(min(50, epochs)), "--patience", "50",
                         "--output", str(prefix)])
                    finished += 1


def evaluate(systems: list[str], models: list[str]) -> None:
    seed_dir = ROOT / "results" / "expansion" / "seed_maps"
    regime_dir = ROOT / "results" / "expansion" / "regime_maps"
    seed_dir.mkdir(parents=True, exist_ok=True)
    regime_dir.mkdir(parents=True, exist_ok=True)
    for system in systems:
        short = SYSTEMS[system]["short"]
        for axis in SYSTEMS[system]["axes"]:
            seed_paths = []
            for seed in (0, 1, 2):
                output = seed_dir / f"{short}_{axis}_s{seed}.csv"
                seed_paths.append(output)
                if not output.exists():
                    run([str(PYTHON), "scripts/evaluate_expansion_grid.py", "--system", system,
                         "--axis", axis, "--seed", str(seed), "--models", *models,
                         "--output", str(output)])
            aggregate = regime_dir / f"{short}_{axis}_3seed.csv"
            run([str(PYTHON), "scripts/aggregate_regime_maps.py", "--inputs",
                 *[str(path) for path in seed_paths], "--output", str(aggregate)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["data", "train", "evaluate", "all"], default="all")
    parser.add_argument("--systems", nargs="+", choices=list(SYSTEMS), default=list(SYSTEMS))
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    if args.stage in {"data", "all"}:
        generate_data(args.systems)
    if args.stage in {"train", "all"}:
        train(args.systems, args.models, args.epochs)
    if args.stage in {"evaluate", "all"}:
        evaluate(args.systems, args.models)
    metadata = {
        "systems": args.systems, "models": args.models, "epochs": args.epochs,
        "stage": args.stage, "completed_at_unix": time.time(),
        "profile": MODELS, "evaluation_seed": 1000,
    }
    path = ROOT / "results" / "expansion" / "run_metadata.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("EXPANSION STAGE COMPLETE", flush=True)


if __name__ == "__main__":
    main()

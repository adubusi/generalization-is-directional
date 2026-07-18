"""Run the frozen post-hoc U-Net property-shift seed extension."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from run_cfdbench_matrix import train_and_evaluate


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (3, 4, 5, 6, 7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data-root", type=Path,
                        default=ROOT / "data/prepared/cfdbench_cavity")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cfdbench/full")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cfdbench_cavity.json")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    started = time.time()
    completed = []
    for seed in SEEDS:
        train_and_evaluate(
            "directional_prop", args.data_root / "directional_prop", "unet", seed,
            config["optimization"], args.output, args.device,
        )
        completed.append({"protocol": "directional_prop", "model": "unet", "seed": seed})
        print(json.dumps({"completed": completed[-1]}), flush=True)
    manifest = {
        "amendment": "post-hoc U-Net property-shift seed robustness",
        "added_seeds": list(SEEDS),
        "completed": completed,
        "count": len(completed),
        "elapsed_seconds": time.time() - started,
        "unchanged_optimization": config["optimization"],
    }
    destination = ROOT / "results/cfdbench/property_seed_extension_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

"""Evaluate the added U-Net property-shift seeds with the frozen rollout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SEEDS = (3, 4, 5, 6, 7)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--horizon", type=int, default=10)
    args = parser.parse_args()
    evaluator = ROOT / "scripts/evaluate_cfdbench_rollout.py"
    checkpoint_root = ROOT / "results/cfdbench/full/directional_prop/checkpoints"
    prepared = ROOT / "data/prepared/cfdbench_cavity/directional_prop"
    raw_root = ROOT / "data/public/cfdbench/cavity"
    output_root = ROOT / "results/cfdbench/rollout/directional_prop"
    completed = []
    started = time.time()
    for seed in SEEDS:
        output = output_root / f"unet_s{seed}"
        command = [
            sys.executable, str(evaluator),
            "--checkpoint", str(checkpoint_root / f"unet_s{seed}.pt"),
            "--data", str(prepared / "test.npz"),
            "--records", str(prepared / "test.jsonl"),
            "--raw-root", str(raw_root),
            "--output", str(output),
            "--horizon", str(args.horizon),
            "--device", args.device,
        ]
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr or result.stdout)
        completed.append({"seed": seed, "summary": str(output.with_suffix(".json"))})
        print(json.dumps(completed[-1]), flush=True)
    manifest = {
        "added_seeds": list(SEEDS), "horizon": args.horizon,
        "completed": completed, "elapsed_seconds": time.time() - started,
    }
    destination = ROOT / "results/cfdbench/property_seed_rollout_manifest.json"
    destination.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

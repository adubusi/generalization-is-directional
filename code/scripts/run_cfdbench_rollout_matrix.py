"""Evaluate every frozen CFDBench checkpoint with the registered rollout protocol."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_MODELS = {
    "official": ("unet", "fno", "ffno", "mgno", "deeponet"),
    "directional_bc": ("unet", "fno", "ffno", "mgno"),
    "directional_prop": ("unet", "fno", "ffno", "mgno"),
    "directional_geo": ("unet", "fno", "ffno", "mgno"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    evaluator = ROOT / "scripts" / "evaluate_cfdbench_rollout.py"
    raw_root = ROOT / "data" / "public" / "cfdbench" / "cavity"
    prepared_root = ROOT / "data" / "prepared" / "cfdbench_cavity"
    checkpoint_root = ROOT / "results" / "cfdbench" / "full"
    output_root = ROOT / "results" / "cfdbench" / "rollout"
    jobs = [
        (protocol, model, seed)
        for protocol, models in PROTOCOL_MODELS.items()
        for model in models
        for seed in range(3)
    ]
    completed, skipped, failures = [], [], []
    started = time.time()
    for number, (protocol, model, seed) in enumerate(jobs, start=1):
        output = output_root / protocol / f"{model}_s{seed}"
        summary_path = output.with_suffix(".json")
        if summary_path.exists() and not args.force:
            skipped.append(str(summary_path.relative_to(ROOT)))
            print(f"[{number:02d}/{len(jobs)}] skip {protocol} {model} seed={seed}", flush=True)
            continue
        command = [
            sys.executable, str(evaluator),
            "--checkpoint", str(checkpoint_root / protocol / "checkpoints" / f"{model}_s{seed}.pt"),
            "--data", str(prepared_root / protocol / "test.npz"),
            "--records", str(prepared_root / protocol / "test.jsonl"),
            "--raw-root", str(raw_root),
            "--output", str(output),
            "--horizon", str(args.horizon),
            "--device", args.device,
        ]
        print(f"[{number:02d}/{len(jobs)}] run  {protocol} {model} seed={seed}", flush=True)
        result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        if result.returncode:
            failure = {
                "protocol": protocol, "model": model, "seed": seed,
                "returncode": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr,
            }
            failures.append(failure)
            print(result.stderr, file=sys.stderr, flush=True)
        else:
            completed.append(str(summary_path.relative_to(ROOT)))
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            h1 = summary["horizons"][0]["case_balanced_mean_relative_l2"]
            h10 = summary["horizons"][-1]["case_balanced_mean_relative_l2"]
            print(
                f"           cases={summary['eligible_cases']}/{summary['total_test_cases']} "
                f"H1={h1:.5g} H10={h10:.5g} growth={summary['horizon_10_over_1_error']:.3g}",
                flush=True,
            )
    manifest = {
        "expected_jobs": len(jobs),
        "completed": completed,
        "skipped": skipped,
        "failures": failures,
        "elapsed_seconds": time.time() - started,
        "horizon": args.horizon,
        "device": args.device,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({key: value if not isinstance(value, list) else len(value)
                      for key, value in manifest.items()}, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

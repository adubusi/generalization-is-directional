"""Run or resume the amended 51-model CFDBench experiment matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], log_path: Path, oom_retries: int = 2) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(oom_retries + 1):
        started = time.time()
        with log_path.open("a", encoding="utf-8") as handle:
            offset = handle.tell()
            handle.write(json.dumps({
                "command": command, "started": started, "attempt": attempt + 1,
            }) + "\n")
            handle.flush()
            process = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
            handle.write(json.dumps({
                "returncode": process.returncode, "elapsed_seconds": time.time() - started,
            }) + "\n")
            handle.flush()
        if not process.returncode:
            time.sleep(5)
            return
        recent_output = log_path.read_text(encoding="utf-8", errors="replace")[offset:]
        is_oom = "out of memory" in recent_output.lower()
        if not is_oom or attempt == oom_retries:
            raise subprocess.CalledProcessError(process.returncode, command)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"oom_retry_after_seconds": 20}) + "\n")
        time.sleep(20)


def train_and_evaluate(protocol: str, data_dir: Path, model: str, seed: int,
                       optimization: dict, output_root: Path, device: str) -> None:
    run_name = f"{model}_s{seed}"
    checkpoint_prefix = output_root / protocol / "checkpoints" / run_name
    log_path = output_root / protocol / "logs" / f"{run_name}.log"
    checkpoint = checkpoint_prefix.with_suffix(".pt")
    if not checkpoint.exists():
        command = [
            sys.executable, "scripts/train_cfdbench.py",
            "--train", str(data_dir / "train.npz"),
            "--dev", str(data_dir / "dev.npz"),
            "--model", model,
            "--seed", str(seed),
            "--epochs", str(optimization["epochs"]),
            "--min-epochs", str(optimization["min_epochs"]),
            "--patience", str(optimization["patience"]),
            "--batch-size", str(optimization["batch_size"]),
            "--learning-rate", str(optimization["learning_rate"]),
            "--width", str(optimization["width"]),
            "--modes", str(optimization["modes"]),
            "--device", device,
            "--output", str(checkpoint_prefix),
        ]
        run(command, log_path)
    for split in ("dev", "test"):
        eval_prefix = output_root / protocol / "evaluations" / f"{run_name}_{split}"
        if eval_prefix.with_suffix(".json").exists():
            continue
        command = [
            sys.executable, "scripts/evaluate_cfdbench.py",
            "--checkpoint", str(checkpoint),
            "--data", str(data_dir / f"{split}.npz"),
            "--records", str(data_dir / f"{split}.jsonl"),
            "--batch-size", str(max(optimization["batch_size"], 8)),
            "--device", device,
            "--output", str(eval_prefix),
        ]
        run(command, log_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path,
                        default=ROOT / "data/prepared/cfdbench_cavity")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cfdbench/full")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/cfdbench_cavity.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only-protocol", choices=[
        "official", "directional_bc", "directional_prop", "directional_geo"
    ])
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    protocols = [args.only_protocol] if args.only_protocol else [
        "official", "directional_bc", "directional_prop", "directional_geo"
    ]
    manifest = []
    for protocol in protocols:
        models = config["models"] if protocol == "official" else config["directional_models"]
        for model in models:
            for seed in config["seeds"]:
                train_and_evaluate(
                    protocol, args.data_root / protocol, model, seed,
                    config["optimization"], args.output, args.device,
                )
                manifest.append({"protocol": protocol, "model": model, "seed": seed})
                print(json.dumps({"completed": manifest[-1]}), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "matrix_manifest.json").write_text(
        json.dumps({"runs": manifest, "count": len(manifest)}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

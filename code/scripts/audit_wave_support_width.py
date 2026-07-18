"""Audit Wave support-width data, CUDA checkpoints, and evaluation tables."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    checksum_files = sorted((ROOT / "data" / "support_width").rglob("*.sha256.json"))
    verified = 0
    for checksum_file in checksum_files:
        for name, expected in json.loads(checksum_file.read_text(encoding="utf-8")).items():
            if sha256(checksum_file.parent / name) != expected:
                raise RuntimeError(f"checksum mismatch: {checksum_file.parent / name}")
            verified += 1
    checkpoint_dir = ROOT / "results" / "support_width" / "checkpoints"
    checkpoints = sorted(checkpoint_dir.glob("*.pt"))
    metadata = [json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(checkpoint_dir.glob("*.json"))]
    seed_rows = list(csv.DictReader(
        (ROOT / "results" / "support_width" / "seed_results.csv").open(encoding="utf-8")
    ))
    aggregate_rows = list(csv.DictReader(
        (ROOT / "results" / "support_width" / "aggregate_results.csv").open(encoding="utf-8")
    ))
    report = {
        "dataset_prefixes": len(checksum_files),
        "verified_artifact_checksums": verified,
        "checkpoints": len(checkpoints), "checkpoint_metadata": len(metadata),
        "cuda_training_runs": sum(row.get("device", "").startswith("cuda") for row in metadata),
        "seed_evaluation_rows": len(seed_rows), "aggregate_rows": len(aggregate_rows),
        "minimum_stable_fraction": min(float(row["stable_fraction"]) for row in seed_rows),
    }
    expected = (39, 117, 42, 42, 42, 366, 122, 1.0)
    if tuple(report.values()) != expected:
        raise RuntimeError(f"support-width audit failed: {report}")
    report["status"] = "complete"
    (ROOT / "results" / "support_width" / "audit_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

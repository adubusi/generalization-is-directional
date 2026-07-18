"""Audit completeness, checksums, CUDA provenance, and stability of expansion results."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    checksum_files = sorted((ROOT / "data" / "expansion").rglob("*.sha256.json"))
    verified = 0
    for checksum_file in checksum_files:
        entries = json.loads(checksum_file.read_text(encoding="utf-8"))
        for name, expected in entries.items():
            actual = sha256(checksum_file.parent / name)
            if actual != expected:
                raise RuntimeError(f"checksum mismatch: {checksum_file.parent / name}")
            verified += 1

    checkpoint_dir = ROOT / "results" / "expansion" / "checkpoints"
    checkpoints = sorted(checkpoint_dir.glob("*.pt"))
    metadata_paths = sorted(checkpoint_dir.glob("*.json"))
    metadata = [json.loads(path.read_text(encoding="utf-8")) for path in metadata_paths]
    cuda_runs = [row for row in metadata if row.get("device", "").startswith("cuda")]
    if len(checkpoints) != 54 or len(metadata) != 54 or len(cuda_runs) != 54:
        raise RuntimeError("expected 54 complete CUDA checkpoint pairs")

    seed_maps = sorted((ROOT / "results" / "expansion" / "seed_maps").glob("*.csv"))
    seed_rows = []
    for path in seed_maps:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 45:
            raise RuntimeError(f"expected 45 rows in {path}")
        seed_rows.extend(rows)
    regime_maps = sorted((ROOT / "results" / "expansion" / "regime_maps").glob("*.csv"))
    regime_rows = []
    for path in regime_maps:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 45:
            raise RuntimeError(f"expected 45 rows in {path}")
        regime_rows.extend(rows)
    minimum_stability = min(float(row["stable_fraction"]) for row in seed_rows)
    report = {
        "dataset_prefixes": len(checksum_files),
        "verified_artifact_checksums": verified,
        "checkpoints": len(checkpoints),
        "checkpoint_metadata": len(metadata),
        "cuda_training_runs": len(cuda_runs),
        "torch_versions": sorted({row["torch_version"] for row in metadata}),
        "cuda_runtimes": sorted({row["cuda_runtime"] for row in metadata}),
        "gpu_names": sorted({row["gpu_name"] for row in metadata}),
        "seed_maps": len(seed_maps),
        "seed_level_evaluation_rows": len(seed_rows),
        "regime_maps": len(regime_maps),
        "aggregated_rows": len(regime_rows),
        "minimum_stable_fraction": minimum_stability,
        "status": "complete" if minimum_stability == 1.0 else "complete_with_instability",
    }
    output = ROOT / "results" / "expansion" / "audit_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

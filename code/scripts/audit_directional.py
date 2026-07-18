"""Audit the complete directional-diversity experiment."""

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
    checksum_files = sorted((ROOT / "data" / "directional").rglob("*.sha256.json"))
    verified = 0
    for checksum_file in checksum_files:
        entries = json.loads(checksum_file.read_text(encoding="utf-8"))
        for name, expected in entries.items():
            if sha256(checksum_file.parent / name) != expected:
                raise RuntimeError(f"checksum mismatch: {checksum_file.parent / name}")
            verified += 1
    checkpoint_dir = ROOT / "results" / "directional" / "checkpoints"
    checkpoints = sorted(checkpoint_dir.glob("*.pt"))
    metadata = [json.loads(path.read_text(encoding="utf-8"))
                for path in sorted(checkpoint_dir.glob("*.json"))]
    cuda = [row for row in metadata if row.get("device", "").startswith("cuda")]
    seed_maps = sorted((ROOT / "results" / "directional" / "seed_maps").glob("*.csv"))
    seed_rows = []
    for path in seed_maps:
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        if len(rows) != 30:
            raise RuntimeError(f"expected 30 rows in {path}")
        seed_rows.extend(rows)
    regime_maps = sorted((ROOT / "results" / "directional" / "regime_maps").glob("*.csv"))
    regime_rows = []
    for path in regime_maps:
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        if len(rows) != 30:
            raise RuntimeError(f"expected 30 rows in {path}")
        regime_rows.extend(rows)
    report = {
        "dataset_prefixes": len(checksum_files),
        "verified_artifact_checksums": verified,
        "checkpoints": len(checkpoints), "checkpoint_metadata": len(metadata),
        "cuda_training_runs": len(cuda), "seed_maps": len(seed_maps),
        "seed_level_evaluation_rows": len(seed_rows), "regime_maps": len(regime_maps),
        "aggregated_rows": len(regime_rows),
        "minimum_stable_fraction": min(float(row["stable_fraction"]) for row in seed_rows),
    }
    expected = (66, 198, 72, 72, 72, 36, 1080, 12, 360)
    actual = tuple(report[key] for key in (
        "dataset_prefixes", "verified_artifact_checksums", "checkpoints",
        "checkpoint_metadata", "cuda_training_runs", "seed_maps",
        "seed_level_evaluation_rows", "regime_maps", "aggregated_rows",
    ))
    if actual != expected or report["minimum_stable_fraction"] != 1.0:
        raise RuntimeError(f"directional audit failed: {report}")
    report["status"] = "complete"
    output = ROOT / "results" / "directional" / "audit_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

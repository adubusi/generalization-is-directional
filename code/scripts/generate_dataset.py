"""Generate one audited training or support-exclusion evaluation dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpd.datasets import (  # noqa: E402
    generate_directional_training_dataset,
    generate_directional_evaluation_dataset,
    generate_evaluation_dataset,
    generate_training_dataset,
    save_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, choices=[
        "burgers_1d", "darcy_2d", "poisson_geometry_2d", "wave_1d"
    ])
    parser.add_argument("--kind", required=True, choices=["train", "evaluation"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--diversity", type=int, default=4)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--axis", default="parameter")
    parser.add_argument("--training-axis", default=None)
    parser.add_argument("--controlled-nuisance", action="store_true")
    parser.add_argument("--distance", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    pilot = json.loads((ROOT / "configs" / "pilot.json").read_text(encoding="utf-8"))
    supports = json.loads((ROOT / "configs" / "supports.json").read_text(encoding="utf-8"))
    support = supports[args.system]
    if args.kind == "train":
        samples = args.samples or pilot["samples_per_training_set"]
        if args.training_axis:
            arrays, records, summary = generate_directional_training_dataset(
                args.system, support, args.training_axis, args.diversity, samples, args.seed
            )
        else:
            arrays, records, summary = generate_training_dataset(
                args.system, support, args.diversity, samples, args.seed
            )
    else:
        if args.axis not in pilot["evaluation_axes"][args.system]:
            parser.error(f"axis {args.axis!r} is not declared for {args.system}")
        samples = args.samples or support["evaluation_samples"]
        generator = (generate_directional_evaluation_dataset if args.controlled_nuisance
                     else generate_evaluation_dataset)
        arrays, records, summary = generator(
            args.system, support, args.axis, args.distance, samples, args.seed
        )
    checksums = save_dataset(args.output, arrays, records, summary)
    print(json.dumps({
        "output": str(args.output),
        "input_shape": list(arrays["input"].shape),
        "target_shape": list(arrays["target"].shape),
        "records": len(records),
        "checksums": checksums,
    }, indent=2))


if __name__ == "__main__":
    main()

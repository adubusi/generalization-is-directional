"""Materialize the frozen CFDBench cavity protocols as audited NPZ files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpd.cfdbench import (  # noqa: E402
    directional_case_split,
    fit_parameter_stats,
    official_case_split,
    prepare_split,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=["official", "directional"], required=True)
    parser.add_argument("--subset", choices=["bc", "prop", "geo"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-pairs", type=int, default=24)
    parser.add_argument("--stable-state-diff", type=float, default=0.001)
    args = parser.parse_args()

    if args.protocol == "official":
        if args.subset is not None:
            parser.error("--subset is only valid for the directional protocol")
        split = official_case_split(args.root, seed=args.seed)
        support = None
    else:
        if args.subset is None:
            parser.error("--subset is required for the directional protocol")
        split, support = directional_case_split(args.root, args.subset, seed=args.seed)
    stats = fit_parameter_stats(split["train"])
    manifest = {
        "protocol": args.protocol,
        "subset": args.subset,
        "seed": args.seed,
        "support": support,
        "partitions": {},
    }
    for name, cases in split.items():
        prefix = args.output / name
        manifest["partitions"][name] = {
            "cases": [case.uid for case in cases],
            "checksums": prepare_split(
                cases, prefix, stats, support, args.max_pairs,
                args.stable_state_diff, args.protocol, name,
            ),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "output": str(args.output),
        "case_counts": {name: len(cases) for name, cases in split.items()},
        "support": support,
    }, indent=2))


if __name__ == "__main__":
    main()


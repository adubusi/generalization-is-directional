"""Audit, aggregate, and plot the frozen CFDBench experiment matrix."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROTOCOLS = ("official", "directional_bc", "directional_prop", "directional_geo")
OFFICIAL_MODELS = ("unet", "fno", "deeponet", "ffno", "mgno")
DIRECTIONAL_MODELS = ("unet", "fno", "ffno", "mgno")
SEEDS = (0, 1, 2)
LABELS = {"unet": "U-Net", "fno": "FNO", "deeponet": "DeepONet",
          "ffno": "F-FNO", "mgno": "MgNO"}
COLORS = {"unet": "#999999", "fno": "#0072B2", "deeponet": "#E69F00",
          "ffno": "#009E73", "mgno": "#CC79A7"}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    result = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and values[order[stop]] == values[order[start]]:
            stop += 1
        result[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return result


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def main() -> None:
    source = ROOT / "results/cfdbench/full"
    output = ROOT / "results/cfdbench/aggregate"
    output.mkdir(parents=True, exist_ok=True)
    expected, missing = [], []
    summary_rows, case_seed_rows = [], []
    all_stable = True

    for protocol in PROTOCOLS:
        models = OFFICIAL_MODELS if protocol == "official" else DIRECTIONAL_MODELS
        for model in models:
            for seed in SEEDS:
                stem = source / protocol / "evaluations" / f"{model}_s{seed}_test"
                expected.extend([stem.with_suffix(".json"), stem.with_suffix(".jsonl")])
                if not stem.with_suffix(".json").exists() or not stem.with_suffix(".jsonl").exists():
                    missing.append(str(stem))
                    continue
                summary = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
                row = {
                    "protocol": protocol, "model": model, "seed": seed,
                    "cases": summary["cases"], "samples": summary["samples"],
                    "relative_l2": summary["case_balanced_mean_relative_l2"],
                    "normalized_divergence": summary["case_balanced_mean_normalized_divergence"],
                    "stable_case_fraction": summary["stable_case_fraction"],
                }
                summary_rows.append(row)
                all_stable &= row["stable_case_fraction"] == 1.0
                for line in stem.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines():
                    case = json.loads(line)
                    case_seed_rows.append({
                        "protocol": protocol, "model": model, "seed": seed,
                        "case_uid": case["case_uid"], "subset": case["subset"],
                        "support_coordinate": case["support_coordinate"],
                        "support_distance": case["support_distance"],
                        "frames": case["frames"], "relative_l2": case["mean_relative_l2"],
                        "normalized_divergence": case["mean_normalized_divergence"],
                        "stable": case["stable"],
                    })
                    all_stable &= bool(case["stable"])
    if missing:
        raise RuntimeError(f"missing {len(missing)} evaluation stems: {missing}")

    aggregate_rows = []
    for protocol in PROTOCOLS:
        models = OFFICIAL_MODELS if protocol == "official" else DIRECTIONAL_MODELS
        for model in models:
            group = [r for r in summary_rows if r["protocol"] == protocol and r["model"] == model]
            for metric in ("relative_l2", "normalized_divergence", "stable_case_fraction"):
                values = np.array([float(r[metric]) for r in group])
                aggregate_rows.append({
                    "protocol": protocol, "model": model, "metric": metric,
                    "n_seeds": len(values), "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)), "min": float(values.min()),
                    "max": float(values.max()),
                })

    # Average repeated seeds at the case level before distance binning/correlation.
    grouped_cases: dict[tuple, list[dict]] = defaultdict(list)
    for row in case_seed_rows:
        if row["protocol"] != "official":
            grouped_cases[(row["protocol"], row["model"], row["case_uid"])].append(row)
    case_rows = []
    for (protocol, model, case_uid), group in grouped_cases.items():
        case_rows.append({
            "protocol": protocol, "model": model, "case_uid": case_uid,
            "support_coordinate": group[0]["support_coordinate"],
            "support_distance": group[0]["support_distance"],
            "relative_l2_mean_seeds": float(np.mean([r["relative_l2"] for r in group])),
            "relative_l2_sd_seeds": float(np.std([r["relative_l2"] for r in group], ddof=1)),
            "normalized_divergence_mean_seeds": float(np.mean([
                r["normalized_divergence"] for r in group
            ])),
        })

    binned_rows, trend_rows = [], []
    for protocol in PROTOCOLS[1:]:
        distances = np.array(sorted({
            float(r["support_distance"]) for r in case_rows if r["protocol"] == protocol
        }))
        edges = np.unique(np.quantile(distances, [0, .25, .5, .75, 1]))
        for model in DIRECTIONAL_MODELS:
            group = [r for r in case_rows if r["protocol"] == protocol and r["model"] == model]
            x = np.array([float(r["support_distance"]) for r in group])
            y = np.array([float(r["relative_l2_mean_seeds"]) for r in group])
            model_bins = []
            for index in range(len(edges) - 1):
                include = ((x >= edges[index]) & (x <= edges[index + 1]) if index == len(edges) - 2
                           else (x >= edges[index]) & (x < edges[index + 1]))
                values, positions = y[include], x[include]
                if not len(values):
                    continue
                row = {
                    "protocol": protocol, "model": model, "bin": index + 1,
                    "distance_lower": float(edges[index]),
                    "distance_upper": float(edges[index + 1]),
                    "distance_mean": float(positions.mean()), "n_cases": len(values),
                    "relative_l2_mean": float(values.mean()),
                    "relative_l2_sem": float(values.std(ddof=1) / np.sqrt(len(values)))
                    if len(values) > 1 else 0.0,
                }
                binned_rows.append(row)
                model_bins.append(row)
            trend_rows.append({
                "protocol": protocol, "model": model, "n_cases": len(group),
                "spearman_distance_error": spearman(x, y),
                "far_near_ratio": (model_bins[-1]["relative_l2_mean"] /
                                   model_bins[0]["relative_l2_mean"]),
            })

    write_csv(output / "seed_summaries.csv", summary_rows)
    write_csv(output / "model_summaries.csv", aggregate_rows)
    write_csv(output / "directional_case_seed.csv", case_seed_rows)
    write_csv(output / "directional_case_mean.csv", case_rows)
    write_csv(output / "directional_binned.csv", binned_rows)
    write_csv(output / "directional_trends.csv", trend_rows)

    audit = {
        "expected_runs": 51, "observed_runs": len(summary_rows),
        "expected_evaluation_files": len(expected), "missing": missing,
        "all_case_predictions_finite": all_stable,
        "protocol_run_counts": {
            p: sum(r["protocol"] == p for r in summary_rows) for p in PROTOCOLS
        },
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2))
    ax = axes[0, 0]
    official = [r for r in aggregate_rows
                if r["protocol"] == "official" and r["metric"] == "relative_l2"]
    positions = np.arange(len(official))
    ax.bar(positions, [r["mean"] for r in official],
           yerr=[r["sd"] for r in official], capsize=3,
           color=[COLORS[r["model"]] for r in official], edgecolor="white")
    ax.set_xticks(positions, [LABELS[r["model"]] for r in official], rotation=18)
    ax.set_ylabel("case-balanced relative $L_2$")
    ax.set_title("A  Official case split")
    ax.grid(axis="y", alpha=.18)

    titles = {
        "directional_bc": "B  Boundary-condition shift",
        "directional_prop": "C  Property/Reynolds shift",
        "directional_geo": "D  Geometry shift",
    }
    for ax, protocol in zip(axes.flat[1:], PROTOCOLS[1:]):
        for model in DIRECTIONAL_MODELS:
            raw = [r for r in case_rows if r["protocol"] == protocol and r["model"] == model]
            ax.scatter([r["support_distance"] for r in raw],
                       [r["relative_l2_mean_seeds"] for r in raw],
                       s=9, alpha=.18, color=COLORS[model], linewidths=0)
            bins = [r for r in binned_rows if r["protocol"] == protocol and r["model"] == model]
            x = np.array([r["distance_mean"] for r in bins])
            y = np.array([r["relative_l2_mean"] for r in bins])
            e = np.array([r["relative_l2_sem"] for r in bins])
            ax.errorbar(x, y, yerr=e, marker="o", ms=4, lw=1.6, capsize=2,
                        color=COLORS[model], label=LABELS[model])
        ax.set_xlabel("normalized distance from training support")
        ax.set_ylabel("case-balanced relative $L_2$")
        ax.set_yscale("log")
        ax.set_title(titles[protocol])
        ax.grid(alpha=.18, which="both")
    axes[0, 1].legend(frameon=False, ncol=4, fontsize=7.5)
    fig.suptitle("Public CFD benchmark: accuracy and directional support shift", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .965))
    fig.savefig(output / "cfdbench_public_benchmark.png", dpi=300)
    fig.savefig(output / "cfdbench_public_benchmark.pdf")
    plt.close(fig)

    print(json.dumps(audit, indent=2))
    print("\nDirectional trends:")
    for row in trend_rows:
        print(json.dumps(row))


if __name__ == "__main__":
    main()

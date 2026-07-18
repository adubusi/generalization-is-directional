"""Audit, aggregate, and plot the registered CFDBench rollout matrix."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


PROTOCOL_MODELS = {
    "official": ("unet", "fno", "ffno", "mgno", "deeponet"),
    "directional_bc": ("unet", "fno", "ffno", "mgno"),
    "directional_prop": ("unet", "fno", "ffno", "mgno"),
    "directional_geo": ("unet", "fno", "ffno", "mgno"),
}
DISPLAY = {
    "unet": "U-Net", "fno": "FNO", "ffno": "F-FNO",
    "mgno": "MgNO", "deeponet": "DeepONet",
}
TITLES = {
    "official": "Official case split",
    "directional_bc": "Boundary shift",
    "directional_prop": "Property/Reynolds shift",
    "directional_geo": "Geometry shift",
}
COLORS = {
    "unet": "#0072B2", "fno": "#D55E00", "ffno": "#009E73",
    "mgno": "#CC79A7", "deeponet": "#7A7A7A",
}
MARKERS = {"unet": "o", "fno": "s", "ffno": "^", "mgno": "D", "deeponet": "P"}


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sample_sd(values: list[float]) -> float:
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=ROOT / "results" / "cfdbench" / "rollout")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results" / "cfdbench" / "rollout_aggregate")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    full_one_step: dict[tuple[str, str, int], float] = {}
    one_step_path = ROOT / "results" / "cfdbench" / "aggregate" / "seed_summaries.csv"
    with one_step_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            full_one_step[(row["protocol"], row["model"], int(row["seed"]))] = float(row["relative_l2"])

    seed_rows: list[dict] = []
    missing, invalid = [], []
    for protocol, models in PROTOCOL_MODELS.items():
        for model in models:
            for seed in range(3):
                path = args.input / protocol / f"{model}_s{seed}.json"
                if not path.exists():
                    missing.append(str(path))
                    continue
                summary = json.loads(path.read_text(encoding="utf-8"))
                if summary["model"] != model or int(summary["seed"]) != seed:
                    invalid.append(f"metadata mismatch: {path}")
                for horizon in summary["horizons"]:
                    numeric = [
                        horizon["case_balanced_mean_relative_l2"],
                        horizon["case_balanced_mean_normalized_divergence"],
                        horizon["stable_case_fraction"],
                    ]
                    if not all(math.isfinite(float(value)) for value in numeric):
                        invalid.append(f"nonfinite horizon metrics: {path}")
                    seed_rows.append({
                        "protocol": protocol, "model": model, "seed": seed,
                        "horizon": int(horizon["horizon"]),
                        "time_seconds": float(horizon["time_seconds"]),
                        "eligible_cases": int(summary["eligible_cases"]),
                        "total_test_cases": int(summary["total_test_cases"]),
                        "eligible_case_fraction": float(summary["eligible_case_fraction"]),
                        "eligible_common_starts": int(summary["eligible_common_starts"]),
                        "total_prepared_test_starts": int(summary["total_prepared_test_starts"]),
                        "eligible_start_fraction": float(summary["eligible_start_fraction"]),
                        "relative_l2": float(horizon["case_balanced_mean_relative_l2"]),
                        "normalized_divergence": float(horizon["case_balanced_mean_normalized_divergence"]),
                        "stable_case_fraction": float(horizon["stable_case_fraction"]),
                        "full_test_one_step_relative_l2": full_one_step[(protocol, model, seed)],
                    })
    if missing or invalid:
        raise RuntimeError(json.dumps({"missing": missing, "invalid": invalid}, indent=2))
    expected = sum(len(models) * 3 * 10 for models in PROTOCOL_MODELS.values())
    if len(seed_rows) != expected:
        raise RuntimeError(f"expected {expected} seed-horizon rows, found {len(seed_rows)}")

    aggregate_rows: list[dict] = []
    endpoint_rows: list[dict] = []
    for protocol, models in PROTOCOL_MODELS.items():
        for model in models:
            model_rows = [row for row in seed_rows
                          if row["protocol"] == protocol and row["model"] == model]
            for horizon in range(1, 11):
                rows = [row for row in model_rows if row["horizon"] == horizon]
                errors = [row["relative_l2"] for row in rows]
                divergences = [row["normalized_divergence"] for row in rows]
                stable = [row["stable_case_fraction"] for row in rows]
                aggregate_rows.append({
                    "protocol": protocol, "model": model, "horizon": horizon,
                    "time_seconds": 0.1 * horizon, "n_seeds": len(rows),
                    "relative_l2_mean": float(np.mean(errors)),
                    "relative_l2_sd": sample_sd(errors),
                    "normalized_divergence_mean": float(np.mean(divergences)),
                    "normalized_divergence_sd": sample_sd(divergences),
                    "stable_case_fraction_mean": float(np.mean(stable)),
                })
            h1 = [row["relative_l2"] for row in model_rows if row["horizon"] == 1]
            h10 = [row["relative_l2"] for row in model_rows if row["horizon"] == 10]
            full_h1 = sorted({(row["seed"], row["full_test_one_step_relative_l2"])
                              for row in model_rows})
            growth = [end / max(start, 1e-12) for start, end in zip(h1, h10)]
            endpoint_rows.append({
                "protocol": protocol, "model": model, "n_seeds": 3,
                "eligible_cases": model_rows[0]["eligible_cases"],
                "total_test_cases": model_rows[0]["total_test_cases"],
                "eligible_case_fraction": model_rows[0]["eligible_case_fraction"],
                "eligible_common_starts": model_rows[0]["eligible_common_starts"],
                "total_prepared_test_starts": model_rows[0]["total_prepared_test_starts"],
                "eligible_start_fraction": model_rows[0]["eligible_start_fraction"],
                "full_test_h1_mean": float(np.mean([value for _, value in full_h1])),
                "full_test_h1_sd": sample_sd([value for _, value in full_h1]),
                "common_cohort_h1_mean": float(np.mean(h1)),
                "common_cohort_h1_sd": sample_sd(h1),
                "common_cohort_h10_mean": float(np.mean(h10)),
                "common_cohort_h10_sd": sample_sd(h10),
                "h10_over_h1_mean": float(np.mean(growth)),
                "h10_over_h1_sd": sample_sd(growth),
                "h10_stable_case_fraction_mean": float(np.mean([
                    row["stable_case_fraction"] for row in model_rows if row["horizon"] == 10
                ])),
            })

    seed_fields = list(seed_rows[0])
    aggregate_fields = list(aggregate_rows[0])
    endpoint_fields = list(endpoint_rows[0])
    write_csv(args.output / "rollout_seed_horizon.csv", seed_rows, seed_fields)
    write_csv(args.output / "rollout_model_horizon.csv", aggregate_rows, aggregate_fields)
    write_csv(args.output / "rollout_endpoints.csv", endpoint_rows, endpoint_fields)

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.25), sharex=True)
    for ax, protocol in zip(axes.flat, PROTOCOL_MODELS):
        for model in PROTOCOL_MODELS[protocol]:
            rows = [row for row in aggregate_rows
                    if row["protocol"] == protocol and row["model"] == model]
            x = np.array([row["horizon"] for row in rows])
            mean = np.array([row["relative_l2_mean"] for row in rows])
            seed_curves = np.array([
                [row["relative_l2"] for row in seed_rows
                 if row["protocol"] == protocol and row["model"] == model
                 and row["seed"] == seed]
                for seed in range(3)
            ])
            ax.plot(x, mean, color=COLORS[model], marker=MARKERS[model],
                    markersize=3.2, linewidth=1.45, label=DISPLAY[model])
            ax.fill_between(x, np.min(seed_curves, axis=0), np.max(seed_curves, axis=0),
                            color=COLORS[model], alpha=0.13, linewidth=0)
        ax.set_title(TITLES[protocol])
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 4, 6, 8, 10])
        ax.grid(True, which="major", alpha=0.22, linewidth=0.55)
        ax.grid(True, which="minor", axis="y", alpha=0.1, linewidth=0.4)
    axes[0, 0].set_ylabel("Case-balanced relative $L^2$ error")
    axes[1, 0].set_ylabel("Case-balanced relative $L^2$ error")
    axes[1, 0].set_xlabel("Autoregressive horizon (0.1 s steps)")
    axes[1, 1].set_xlabel("Autoregressive horizon (0.1 s steps)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 1.005))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.05, w_pad=1.0)
    fig.savefig(args.output / "cfdbench_rollout.pdf", bbox_inches="tight")
    fig.savefig(args.output / "cfdbench_rollout.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    audit = {
        "expected_checkpoints": 51,
        "observed_checkpoints": len(seed_rows) // 10,
        "seed_horizon_rows": len(seed_rows),
        "all_metrics_finite": True,
        "missing": missing,
        "invalid": invalid,
        "common_cohort_warning": (
            "Rollout H1 and H10 use the same horizon-10-eligible starts; full-test H1 is "
            "reported separately and must not be compared as if cohorts were identical."
        ),
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

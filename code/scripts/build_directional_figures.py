"""Summarize axis-aligned diversity effects and their null count dependence."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


REGIME = ROOT / "results" / "directional" / "regime_maps"
COLORS = {"unet": "#D55E00", "fno": "#0072B2"}
PANELS = [
    ("Wave", "parameter", "speed", "spectrum", "Speed", "Spectrum"),
    ("Wave", "initial condition", "spectrum", "speed", "Spectrum", "Speed"),
    ("Poisson", "parameter", "reaction", "geometry", "Reaction", "Geometry"),
    ("Poisson", "geometry", "geometry", "reaction", "Geometry", "Reaction"),
]


def path_for(system: str, train: str, evaluation: str) -> Path:
    short = system.lower()
    axis = "initial_condition" if evaluation == "initial condition" else evaluation
    return REGIME / f"{short}_{train}_to_{axis}_3seed.csv"


def load(path: Path, model: str, diversity: int):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["model"] == model and int(row["diversity"]) == diversity]
    return sorted(rows, key=lambda row: float(row["support_distance"]))


def configure():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def main() -> None:
    configure()
    figure_dir = ROOT / "results" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    figure, axes = plt.subplots(2, 2, figsize=(8.2, 6.4), sharex=True)
    for ax, (system, evaluation, aligned, crossed, aligned_label, crossed_label) in zip(axes.flat, PANELS):
        for model in ("unet", "fno"):
            for training, label, linestyle in ((aligned, aligned_label, "-"),
                                               (crossed, crossed_label, "--")):
                rows = load(path_for(system, training, evaluation), model, 8)
                x = [float(r["support_distance"]) for r in rows]
                y = [float(r["mean_relative_l2"]) for r in rows]
                sd = [float(r["sd_relative_l2"]) for r in rows]
                ax.plot(x, y, color=COLORS[model], ls=linestyle, marker="o", ms=3.8,
                        lw=1.6, label=f"{model.upper()}, {label}-trained")
                ax.fill_between(x, np.maximum(1e-4, np.asarray(y)-sd), np.asarray(y)+sd,
                                color=COLORS[model], alpha=0.09, linewidth=0)
                summary.append({
                    "system": system, "evaluation_axis": evaluation,
                    "training_axis": training, "alignment": "aligned" if training == aligned else "crossed",
                    "model": model, "diversity": 8, "id_error": y[0],
                    "max_shift_error": y[-1],
                    "max_shift_error_ratio": float(rows[-1]["mean_error_ratio"]),
                })
        ax.set_yscale("log"); ax.grid(alpha=0.18, which="both")
        ax.set_title(f"{system}: {evaluation} shift")
        ax.set_xlabel("support distance $\\delta$"); ax.set_ylabel("mean relative $L_2$")
    axes[0, 0].legend(frameon=False, fontsize=7.2, ncol=2)
    figure.suptitle("Axis alignment helps parameter shifts but cannot replace missing spectral support (M=8)",
                    fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(figure_dir / "directional_alignment.png", dpi=260)
    figure.savefig(figure_dir / "directional_alignment.pdf")
    plt.close(figure)

    figure, axes = plt.subplots(2, 2, figsize=(8.2, 6.2), sharex=True)
    count_rows = []
    for ax, (system, evaluation, aligned, _, aligned_label, _) in zip(axes.flat, PANELS):
        for model in ("unet", "fno"):
            errors, ratios = [], []
            for diversity in (4, 8, 16):
                rows = load(path_for(system, aligned, evaluation), model, diversity)
                errors.append(float(rows[-1]["mean_relative_l2"]))
                ratios.append(float(rows[-1]["mean_error_ratio"]))
                count_rows.append({
                    "system": system, "evaluation_axis": evaluation,
                    "training_axis": aligned, "model": model, "diversity": diversity,
                    "max_shift_error": errors[-1], "max_shift_error_ratio": ratios[-1],
                })
            ax.plot((4, 8, 16), errors, marker="o", lw=1.6, color=COLORS[model],
                    label=model.upper())
        ax.set_yscale("log"); ax.set_xscale("log", base=2)
        ax.set_xticks((4, 8, 16), labels=("4", "8", "16"))
        ax.set_title(f"{system}: {aligned_label}-aligned")
        ax.set_xlabel("distinct training conditions $M$")
        ax.set_ylabel("relative $L_2$ at $\\delta=2$")
        ax.grid(alpha=0.18, which="both")
    axes[0, 0].legend(frameon=False)
    figure.suptitle("More condition points do not systematically move the extrapolation frontier", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(figure_dir / "directional_diversity_count.png", dpi=260)
    figure.savefig(figure_dir / "directional_diversity_count.pdf")
    plt.close(figure)

    result_dir = ROOT / "results" / "directional"
    with (result_dir / "alignment_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)
    with (result_dir / "diversity_count_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(count_rows[0]))
        writer.writeheader(); writer.writerows(count_rows)

    phase_rows = list(csv.DictReader(
        (ROOT / "results" / "mechanism" / "wave_phase_probe.csv").open(encoding="utf-8")
    ))
    correlations = {}
    for model in ("unet", "fno"):
        selected = [r for r in phase_rows if r["model"] == model and int(r["mode"]) <= 6
                    and float(r["phase_support_distance"]) > 0]
        x = np.log([float(r["phase_support_distance"]) for r in selected])
        y = np.log(np.maximum(1e-8, [float(r["initial_normalized_error"]) for r in selected]))
        correlations[model] = {
            "points": len(selected),
            "pearson_log_phase_distance_vs_log_error": float(np.corrcoef(x, y)[0, 1]),
        }
    (ROOT / "results" / "mechanism" / "wave_phase_summary.json").write_text(
        json.dumps(correlations, indent=2), encoding="utf-8"
    )
    print(json.dumps(correlations, indent=2))


if __name__ == "__main__":
    main()

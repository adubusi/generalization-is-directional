"""Plot causal Wave speed- and frequency-support width interventions."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


COLORS_SPEED = {"narrow": "#CC79A7", "baseline": "#0072B2", "wide": "#009E73"}
COLORS_CUTOFF = {"k6": "#CC79A7", "k9": "#E69F00", "k12": "#0072B2", "k18": "#009E73"}


def main():
    path = ROOT / "results" / "support_width" / "aggregate_results.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    figure, axes = plt.subplots(2, 2, figsize=(8.4, 6.4))
    for column, model in enumerate(("unet", "fno")):
        ax = axes[0, column]
        for key, color in COLORS_SPEED.items():
            q = sorted([r for r in rows if r["experiment"] == "speed" and r["model"] == model
                        and r["train_key"] == key], key=lambda r: float(r["test_value"]))
            x = np.array([float(r["test_value"]) for r in q])
            y = np.array([float(r["mean_relative_l2"]) for r in q])
            sd = np.array([float(r["sd_relative_l2"]) for r in q])
            bounds = f"[{float(q[0]['train_support_lower']):.1f}, {float(q[0]['train_support_upper']):.1f}]"
            ax.plot(x, y, marker="o", ms=3.5, lw=1.6, color=color, label=bounds)
            ax.fill_between(x, np.maximum(1e-4, y-sd), y+sd, color=color, alpha=0.12, linewidth=0)
        ax.set_yscale("log"); ax.grid(alpha=0.18, which="both")
        ax.set_title(f"{model.upper()}: speed-support width")
        ax.set_xlabel("test wave speed $c$"); ax.set_ylabel("mean relative $L_2$")
        if column == 0: ax.legend(frameon=False, title="training support")

        ax = axes[1, column]
        for key, color in COLORS_CUTOFF.items():
            q = sorted([r for r in rows if r["experiment"] == "cutoff" and r["model"] == model
                        and r["train_key"] == key], key=lambda r: float(r["test_value"]))
            x = np.array([float(r["test_value"]) for r in q])
            y = np.array([float(r["mean_relative_l2"]) for r in q])
            sd = np.array([float(r["sd_relative_l2"]) for r in q])
            ax.plot(x, y, marker="o", ms=3.5, lw=1.6, color=color, label=f"$K_{{train}}={key[1:]}$")
            ax.fill_between(x, np.maximum(1e-4, y-sd), y+sd, color=color, alpha=0.12, linewidth=0)
        ax.set_yscale("log"); ax.grid(alpha=0.18, which="both")
        ax.set_title(f"{model.upper()}: frequency-support width")
        ax.set_xlabel("test maximum mode $K_{test}$"); ax.set_ylabel("mean relative $L_2$")
        if column == 0: ax.legend(frameon=False, ncol=2)
    figure.suptitle("Support expansion moves the frontier only when the architecture can exploit it",
                    fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    out = ROOT / "results" / "figures" / "wave_support_width"
    figure.savefig(out.with_suffix(".png"), dpi=260)
    figure.savefig(out.with_suffix(".pdf"))
    plt.close(figure)


if __name__ == "__main__":
    main()

"""Build the pilot's cross-system axis-specificity figure and summary table."""

from __future__ import annotations

import csv
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


SYSTEMS = {
    "Burgers": {
        "Parameter": ROOT / "results/regime_maps/burgers_parameter_3seed.csv",
        "Initial condition": ROOT / "results/regime_maps/burgers_initial_condition_3seed.csv",
        "Resolution": ROOT / "results/regime_maps/burgers_resolution_3seed.csv",
    },
    "Darcy": {
        "Parameter": ROOT / "results/regime_maps/darcy_parameter_practical_m8_3seed.csv",
        "Boundary condition": ROOT / "results/regime_maps/darcy_boundary_condition_practical_m8_3seed.csv",
        "Resolution": ROOT / "results/regime_maps/darcy_resolution_practical_m8_3seed.csv",
    },
}


def load_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle)
                if int(row["diversity"]) == 8 and row["model"] in {"unet", "fno"}]


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True)
    colors = {"unet": "#D55E00", "fno": "#0072B2"}
    labels = {"unet": "U-Net", "fno": "FNO"}
    summary = []
    for row_index, (system, axis_map) in enumerate(SYSTEMS.items()):
        for column_index, (axis_name, path) in enumerate(axis_map.items()):
            ax = axes[row_index, column_index]
            rows = load_rows(path)
            for model in ("unet", "fno"):
                model_rows = sorted((r for r in rows if r["model"] == model),
                                    key=lambda r: float(r["support_distance"]))
                x = [float(r["support_distance"]) for r in model_rows]
                y = [float(r["mean_relative_l2"]) for r in model_rows]
                sd = [float(r["sd_relative_l2"]) for r in model_rows]
                ax.plot(x, y, marker="o", lw=1.8, color=colors[model], label=labels[model])
                lower = [max(1e-4, value - spread) for value, spread in zip(y, sd)]
                upper = [value + spread for value, spread in zip(y, sd)]
                ax.fill_between(x, lower, upper, color=colors[model], alpha=0.14, linewidth=0)
                summary.append({
                    "system": system, "axis": axis_name, "model": model,
                    "diversity": 8, "seeds": model_rows[-1]["seeds"],
                    "id_mean_relative_l2": y[0], "max_shift_mean_relative_l2": y[-1],
                    "max_shift_sd_relative_l2": sd[-1],
                    "max_shift_error_ratio": float(model_rows[-1]["mean_error_ratio"]),
                })
            ax.set_yscale("log")
            ax.set_title(axis_name)
            ax.grid(alpha=0.2, which="both")
            if column_index == 0:
                ax.set_ylabel(f"{system}\nmean relative $L_2$")
            if row_index == 1:
                ax.set_xlabel("support distance $\\delta$")
    axes[0, 0].legend(frameon=False, loc="upper left")
    figure.suptitle("Generalization is axis- and system-specific (M=8; mean ± SD across 3 seeds)",
                    fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    out_dir = ROOT / "results" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_dir / "core_axis_specificity.png", dpi=240)
    figure.savefig(out_dir / "core_axis_specificity.pdf")
    with (ROOT / "results" / "core_axis_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"wrote {len(summary)} summary rows and core figure")


if __name__ == "__main__":
    main()

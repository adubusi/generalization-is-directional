"""Build Times New Roman figures for the complete four-system study."""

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
    "Poisson geometry": {
        "Parameter": ROOT / "results/expansion/regime_maps/poisson_parameter_3seed.csv",
        "Geometry": ROOT / "results/expansion/regime_maps/poisson_geometry_3seed.csv",
        "Resolution": ROOT / "results/expansion/regime_maps/poisson_resolution_3seed.csv",
    },
    "Wave": {
        "Parameter": ROOT / "results/expansion/regime_maps/wave_parameter_3seed.csv",
        "Initial condition": ROOT / "results/expansion/regime_maps/wave_initial_condition_3seed.csv",
        "Resolution": ROOT / "results/expansion/regime_maps/wave_resolution_3seed.csv",
    },
}
COLORS = {"unet": "#D55E00", "fno": "#0072B2", "deeponet": "#009E73"}
LABELS = {"unet": "U-Net", "fno": "FNO", "deeponet": "DeepONet"}


def configure() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 8.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def load_rows(path: Path, models: tuple[str, ...]):
    with path.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle)
                if int(row["diversity"]) == 8 and row["model"] in models]


def draw_panel(ax, path: Path, models: tuple[str, ...], summary: list[dict], system, axis):
    rows = load_rows(path, models)
    for model in models:
        model_rows = sorted((r for r in rows if r["model"] == model),
                            key=lambda r: float(r["support_distance"]))
        x = [float(r["support_distance"]) for r in model_rows]
        y = [float(r["mean_relative_l2"]) for r in model_rows]
        sd = [float(r["sd_relative_l2"]) for r in model_rows]
        ax.plot(x, y, marker="o", ms=4, lw=1.6, color=COLORS[model], label=LABELS[model])
        ax.fill_between(x, [max(1e-4, a-b) for a, b in zip(y, sd)],
                        [a+b for a, b in zip(y, sd)], color=COLORS[model],
                        alpha=0.13, linewidth=0)
        summary.append({
            "system": system, "axis": axis, "model": model, "diversity": 8,
            "seeds": model_rows[-1]["seeds"], "id_mean_relative_l2": y[0],
            "max_shift_mean_relative_l2": y[-1],
            "max_shift_sd_relative_l2": sd[-1],
            "max_shift_error_ratio": float(model_rows[-1]["mean_error_ratio"]),
        })
    ax.set_yscale("log")
    ax.grid(alpha=0.18, which="both")


def save_summary(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    configure()
    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    models = ("unet", "fno")
    summary = []
    figure, axes = plt.subplots(4, 3, figsize=(11, 10.2), sharex=True)
    for row_index, (system, axis_map) in enumerate(SYSTEMS.items()):
        for col_index, (axis, path) in enumerate(axis_map.items()):
            ax = axes[row_index, col_index]
            draw_panel(ax, path, models, summary, system, axis)
            ax.set_title(axis)
            if col_index == 0:
                ax.set_ylabel(f"{system}\nmean relative $L_2$")
            if row_index == 3:
                ax.set_xlabel("support distance $\\delta$")
    axes[0, 0].legend(frameon=False, loc="best")
    figure.suptitle("Generalization regimes across four physical systems (M=8; mean ± SD, 3 seeds)",
                    fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.975))
    figure.savefig(out / "four_system_axis_specificity.png", dpi=260)
    figure.savefig(out / "four_system_axis_specificity.pdf")
    plt.close(figure)
    save_summary(ROOT / "results" / "four_system_axis_summary.csv", summary)

    expansion = {key: SYSTEMS[key] for key in ("Poisson geometry", "Wave")}
    appendix_summary = []
    figure, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    for row_index, (system, axis_map) in enumerate(expansion.items()):
        for col_index, (axis, path) in enumerate(axis_map.items()):
            ax = axes[row_index, col_index]
            draw_panel(ax, path, ("unet", "fno", "deeponet"), appendix_summary, system, axis)
            ax.set_title(axis)
            if col_index == 0:
                ax.set_ylabel(f"{system}\nmean relative $L_2$")
            if row_index == 1:
                ax.set_xlabel("support distance $\\delta$")
    axes[0, 0].legend(frameon=False, loc="best")
    figure.suptitle("Complete expansion results, including DeepONet (M=8; mean ± SD, 3 seeds)",
                    fontsize=12)
    figure.tight_layout(rect=(0, 0, 1, 0.965))
    figure.savefig(out / "expansion_all_models.png", dpi=260)
    figure.savefig(out / "expansion_all_models.pdf")
    plt.close(figure)
    save_summary(ROOT / "results" / "expansion_all_models_summary.csv", appendix_summary)
    print(f"wrote {len(summary)} main and {len(appendix_summary)} appendix summary rows")


if __name__ == "__main__":
    main()

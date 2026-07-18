"""Aggregate eight U-Net property seeds and diagnose the frozen abnormal sample."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from gpd.models import build_model  # noqa: E402


SEEDS = tuple(range(8))


def relative_l2(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    numerator = np.linalg.norm((prediction - target).reshape(len(target), -1), axis=1)
    denominator = np.linalg.norm(target.reshape(len(target), -1), axis=1)
    return numerator / np.maximum(denominator, 1e-12)


def predict(checkpoint_path: Path, inputs: np.ndarray, device: str,
            batch_size: int = 16) -> np.ndarray:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = build_model(
        checkpoint["model"], tuple(checkpoint["input_shape"]), checkpoint["width"],
        checkpoint["modes"], out_channels=checkpoint["out_channels"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            chunks.append(model(torch.from_numpy(inputs[start:start + batch_size]).to(device)))
    result = torch.cat(chunks).cpu().numpy()
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def describe(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    return {
        "n": len(array), "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)), "median": float(np.median(array)),
        "q1": float(np.quantile(array, 0.25)), "q3": float(np.quantile(array, 0.75)),
        "min": float(np.min(array)), "max": float(np.max(array)),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    output = ROOT / "results/cfdbench/property_seed_robustness"
    output.mkdir(parents=True, exist_ok=True)
    eval_root = ROOT / "results/cfdbench/full/directional_prop/evaluations"
    checkpoint_root = ROOT / "results/cfdbench/full/directional_prop/checkpoints"
    rollout_root = ROOT / "results/cfdbench/rollout/directional_prop"
    prepared = ROOT / "data/prepared/cfdbench_cavity/directional_prop"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    seed_rows, case_rows = [], []
    for seed in SEEDS:
        summary = json.loads((eval_root / f"unet_s{seed}_test.json").read_text(encoding="utf-8"))
        rollout = json.loads((rollout_root / f"unet_s{seed}.json").read_text(encoding="utf-8"))
        seed_rows.append({
            "seed": seed,
            "dev_relative_l2": json.loads(
                (checkpoint_root / f"unet_s{seed}.json").read_text(encoding="utf-8")
            )["best_dev_relative_l2"],
            "full_test_relative_l2": summary["case_balanced_mean_relative_l2"],
            "normalized_divergence": summary["case_balanced_mean_normalized_divergence"],
            "stable_case_fraction": summary["stable_case_fraction"],
            "rollout_h1": rollout["horizons"][0]["case_balanced_mean_relative_l2"],
            "rollout_h10": rollout["horizons"][-1]["case_balanced_mean_relative_l2"],
            "rollout_h10_over_h1": rollout["horizon_10_over_1_error"],
        })
        for line in (eval_root / f"unet_s{seed}_test.jsonl").read_text(
                encoding="utf-8").splitlines():
            row = json.loads(line)
            case_rows.append({"seed": seed, **row})

    full_errors = [row["full_test_relative_l2"] for row in seed_rows]
    nonoutlier_median = float(np.median(full_errors[1:]))
    stable_seed = min(SEEDS[1:], key=lambda seed: abs(full_errors[seed] - nonoutlier_median))
    seed0_cases = [row for row in case_rows if row["seed"] == 0]
    worst_case = max(seed0_cases, key=lambda row: row["mean_relative_l2"])

    blob = np.load(prepared / "test.npz")
    inputs, targets = blob["input"], blob["target"]
    metadata = [json.loads(line) for line in (prepared / "test.jsonl").read_text(
        encoding="utf-8").splitlines()]
    case_indices = np.array([
        index for index, record in enumerate(metadata)
        if record["case_uid"] == worst_case["case_uid"]
    ])
    prediction0_case = predict(
        checkpoint_root / "unet_s0.pt", inputs[case_indices], device,
    )
    case_sample_errors = relative_l2(prediction0_case, targets[case_indices])
    local_index = int(np.argmax(case_sample_errors))
    sample_index = int(case_indices[local_index])
    sample_input = inputs[sample_index:sample_index + 1]
    target = targets[sample_index]

    sample_rows, sample_predictions = [], {}
    for seed in SEEDS:
        prediction = predict(
            checkpoint_root / f"unet_s{seed}.pt", sample_input, device,
        )[0]
        sample_predictions[seed] = prediction
        target_norm = float(np.linalg.norm(target))
        prediction_norm = float(np.linalg.norm(prediction))
        difference = prediction - target
        sample_rows.append({
            "seed": seed, "case_uid": worst_case["case_uid"],
            "frame_index": metadata[sample_index]["frame_index"],
            "support_coordinate": metadata[sample_index]["support_coordinate"],
            "support_distance": metadata[sample_index]["support_distance"],
            "target_l2_norm": target_norm,
            "prediction_l2_norm": prediction_norm,
            "absolute_rmse": float(np.sqrt(np.mean(difference ** 2))),
            "relative_l2": float(np.linalg.norm(difference) / max(target_norm, 1e-12)),
            "max_absolute_component_error": float(np.max(np.abs(difference))),
        })

    summary = {
        "amendment": "post-hoc U-Net property-shift seed robustness",
        "full_test_relative_l2_eight_seed": describe(full_errors),
        "matched_three_seed_relative_l2": describe(full_errors[:3]),
        "added_five_seed_relative_l2": describe(full_errors[3:]),
        "rollout_h10_eight_seed": describe([row["rollout_h10"] for row in seed_rows]),
        "rollout_growth_eight_seed": describe([
            row["rollout_h10_over_h1"] for row in seed_rows
        ]),
        "stable_seed_for_field_comparison": stable_seed,
        "selection_rule": "seed-0 maximum case mean, then maximum frame relative L2",
        "selected_case": worst_case,
        "selected_sample_index": sample_index,
        "selected_frame_index": metadata[sample_index]["frame_index"],
        "selected_sample_metrics": sample_rows,
        "all_finite": bool(all(row["stable_case_fraction"] == 1.0 for row in seed_rows)),
    }
    write_csv(output / "unet_property_seed_summary.csv", seed_rows)
    write_csv(output / "unet_property_case_seed.csv", case_rows)
    write_csv(output / "unet_property_selected_sample.csv", sample_rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 8.5,
        "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 4, figsize=(10.2, 5.35))
    ax = axes[0, 0]
    ax.scatter(SEEDS, full_errors, c=["#D55E00" if seed == 0 else "#0072B2"
                                     for seed in SEEDS], s=35, zorder=3)
    ax.axhline(np.median(full_errors), color="black", linestyle="--", linewidth=1,
               label=f"median = {np.median(full_errors):.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Full-test relative $L^2$")
    ax.set_title("Eight-seed robustness")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(True, alpha=0.2)

    ax = axes[0, 1]
    frame_counts = np.array([row["frames"] for row in seed0_cases])
    ax.scatter([row["support_coordinate"] for row in seed0_cases],
               [row["mean_relative_l2"] for row in seed0_cases],
               s=14 + frame_counts * 1.5, c="#D55E00", alpha=0.72,
               edgecolors="white", linewidths=0.35)
    ax.scatter([worst_case["support_coordinate"]], [worst_case["mean_relative_l2"]],
               s=78, facecolors="none", edgecolors="black", linewidths=1.3)
    ax.set_yscale("log")
    ax.set_xlabel(r"Property coordinate $\log_{10}(\mathrm{Re})$")
    ax.set_ylabel("Seed-0 case error")
    ax.set_title("Failure localizes to short cases")
    ax.text(0.98, 0.04, "marker area $\\propto$ retained frames",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.8)
    ax.grid(True, alpha=0.2)

    target_speed = np.sqrt(np.sum(target ** 2, axis=0))
    pred0 = sample_predictions[0]
    pred_stable = sample_predictions[stable_seed]
    speed0 = np.sqrt(np.sum(pred0 ** 2, axis=0))
    speed_stable = np.sqrt(np.sum(pred_stable ** 2, axis=0))
    error0 = np.sqrt(np.sum((pred0 - target) ** 2, axis=0))
    error_stable = np.sqrt(np.sum((pred_stable - target) ** 2, axis=0))
    field_specs = [
        (axes[0, 2], target_speed, "Target speed", "viridis", 0, float(np.max(target_speed))),
        (axes[0, 3], speed0, "Seed 0 prediction", "viridis", 0, float(np.max(speed0))),
        (axes[1, 0], error0, "Seed 0 vector-error magnitude", "magma", 0,
         float(np.max(error0))),
        (axes[1, 1], speed_stable, f"Seed {stable_seed} prediction", "viridis", 0,
         float(np.max(speed_stable))),
        (axes[1, 2], error_stable, f"Seed {stable_seed} vector-error magnitude",
         "magma", 0, float(np.max(error_stable))),
    ]
    for ax, field, title, cmap, vmin, vmax in field_specs:
        image = ax.imshow(field, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.025)

    seed0_metric = sample_rows[0]
    stable_metric = sample_rows[stable_seed]
    axes[0, 2].text(0.03, 0.04, f"$||y||_2$={seed0_metric['target_l2_norm']:.3g}",
                    transform=axes[0, 2].transAxes, color="white",
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5})
    axes[0, 3].text(0.03, 0.04, f"$||\\hat y||_2$={seed0_metric['prediction_l2_norm']:.3g}",
                    transform=axes[0, 3].transAxes, color="white",
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5})
    axes[1, 0].text(0.03, 0.04,
                    f"RMSE={seed0_metric['absolute_rmse']:.1f}; rel. $L^2$={seed0_metric['relative_l2']:.1f}",
                    transform=axes[1, 0].transAxes, color="white",
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5})
    axes[1, 1].text(0.03, 0.04, f"$||\\hat y||_2$={stable_metric['prediction_l2_norm']:.3g}",
                    transform=axes[1, 1].transAxes, color="white",
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5})
    axes[1, 2].text(0.03, 0.04,
                    f"RMSE={stable_metric['absolute_rmse']:.3f}; rel. $L^2$={stable_metric['relative_l2']:.2f}",
                    transform=axes[1, 2].transAxes, color="white",
                    bbox={"facecolor": "black", "alpha": 0.55, "pad": 1.5})

    ax = axes[1, 3]
    same_sample_errors = [row["relative_l2"] for row in sample_rows]
    ax.bar(SEEDS, same_sample_errors,
           color=["#D55E00" if seed == 0 else "#0072B2" for seed in SEEDS])
    ax.set_yscale("log")
    ax.set_xlabel("Training seed")
    ax.set_ylabel("Same-frame relative $L^2$")
    ax.set_title("Identical input and target")
    ax.grid(True, axis="y", alpha=0.2)

    for label, ax in zip("ABCDEFGH", axes.flat):
        ax.text(-0.13, 1.08, label, transform=ax.transAxes, fontweight="bold",
                fontsize=10, va="bottom")
    fig.suptitle(
        f"U-Net property-shift seed sensitivity: {worst_case['case_uid']}, "
        f"frame {metadata[sample_index]['frame_index']}", y=0.995, fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965), w_pad=1.0, h_pad=1.2)
    fig.savefig(output / "cfdbench_property_unet_failure_diagnostic.pdf",
                bbox_inches="tight")
    fig.savefig(output / "cfdbench_property_unet_failure_diagnostic.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

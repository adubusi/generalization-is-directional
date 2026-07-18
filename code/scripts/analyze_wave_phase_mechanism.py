"""Probe whether wave-operator errors collapse under an unseen phase-distance variable."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "d"))
sys.path.insert(0, str(ROOT / "g"))
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from gpd.models import build_model  # noqa: E402


SPEEDS = np.linspace(0.4, 2.0, 33)
MODES = np.arange(1, 13)
PHASES = np.linspace(0.0, 2.0 * np.pi, 4, endpoint=False)
TRAIN_SPEED = (0.8, 1.2)
TRAIN_MAX_MODE = 6
FINAL_TIME = 0.75
COLORS = {"unet": "#D55E00", "fno": "#0072B2"}


def phase_support_distance(speed: float, mode: int) -> float:
    outside = max(TRAIN_SPEED[0] - speed, speed - TRAIN_SPEED[1], 0.0)
    return outside * mode * FINAL_TIME


def load_model(model_name: str, seed: int, device: str):
    path = ROOT / "results" / "expansion" / "checkpoints" / f"wave_{model_name}_m8_s{seed}.pt"
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = build_model(checkpoint["model"], tuple(checkpoint["input_shape"]),
                        checkpoint["width"], checkpoint["modes"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval()


def build_probe() -> tuple[np.ndarray, np.ndarray, list[dict]]:
    n = 64
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    inputs, targets, metadata = [], [], []
    for speed in SPEEDS:
        for mode in MODES:
            gain = float(np.cos(speed * mode * FINAL_TIME))
            for phase in PHASES:
                initial = np.sin(mode * x + phase)
                inputs.append(np.stack([initial, np.full(n, speed)], axis=0))
                targets.append((gain * initial)[None, :])
                metadata.append({
                    "speed": float(speed), "mode": int(mode), "phase": float(phase),
                    "true_gain": gain,
                    "phase_support_distance": phase_support_distance(float(speed), int(mode)),
                    "frequency_support_distance": max(0.0, (mode - TRAIN_MAX_MODE) / TRAIN_MAX_MODE),
                })
    return np.asarray(inputs, np.float32), np.asarray(targets, np.float32), metadata


def evaluate() -> list[dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    inputs, targets, metadata = build_probe()
    initial = inputs[:, 0]
    initial_energy = np.sum(initial ** 2, axis=1)
    rows = []
    for model_name in ("unet", "fno"):
        for seed in (0, 1, 2):
            model = load_model(model_name, seed, device)
            chunks = []
            with torch.no_grad():
                for start in range(0, len(inputs), 128):
                    batch = torch.from_numpy(inputs[start:start + 128]).to(device)
                    chunks.append(model(batch).cpu().numpy())
            prediction = np.concatenate(chunks)[:, 0]
            predicted_gain = np.sum(prediction * initial, axis=1) / initial_energy
            projected = predicted_gain[:, None] * initial
            error = np.sqrt(np.sum((prediction - targets[:, 0]) ** 2, axis=1) / initial_energy)
            leakage = np.sqrt(np.sum((prediction - projected) ** 2, axis=1) / initial_energy)
            for index, base in enumerate(metadata):
                rows.append({
                    **base, "model": model_name, "seed": seed,
                    "predicted_gain": float(predicted_gain[index]),
                    "gain_abs_error": float(abs(predicted_gain[index] - base["true_gain"])),
                    "initial_normalized_error": float(error[index]),
                    "harmonic_leakage": float(leakage[index]),
                })
    return rows


def mean_sd(values):
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def plot(rows: list[dict], output: Path) -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman"],
        "mathtext.fontset": "stix", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.45))

    ax = axes[0]
    true = [np.cos(speed * 6 * FINAL_TIME) for speed in SPEEDS]
    ax.plot(SPEEDS, true, color="black", ls="--", lw=1.4, label="Exact gain")
    for model in ("unet", "fno"):
        means, spreads = [], []
        for speed in SPEEDS:
            values = [r["predicted_gain"] for r in rows if r["model"] == model
                      and r["mode"] == 6 and np.isclose(r["speed"], speed)]
            mean, sd = mean_sd(values)
            means.append(mean); spreads.append(sd)
        ax.plot(SPEEDS, means, color=COLORS[model], lw=1.6, label=model.upper())
        ax.fill_between(SPEEDS, np.asarray(means)-spreads, np.asarray(means)+spreads,
                        color=COLORS[model], alpha=0.13, linewidth=0)
    ax.axvspan(*TRAIN_SPEED, color="grey", alpha=0.12, label="Training support")
    ax.set_xlabel("wave speed $c$")
    ax.set_ylabel("learned modal gain, $k=6$")
    ax.set_title("A  Transfer-function extrapolation")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.18)

    ax = axes[1]
    bin_edges = np.geomspace(0.03, 8.0, 11)
    for model in ("unet", "fno"):
        centers, means, spreads = [], [], []
        subset = [r for r in rows if r["model"] == model and r["mode"] <= TRAIN_MAX_MODE
                  and r["phase_support_distance"] > 0]
        for low, high in zip(bin_edges[:-1], bin_edges[1:]):
            values = [r["initial_normalized_error"] for r in subset
                      if low <= r["phase_support_distance"] < high]
            if values:
                centers.append(np.sqrt(low * high))
                mean, sd = mean_sd(values); means.append(mean); spreads.append(sd)
        ax.plot(centers, means, marker="o", ms=4, color=COLORS[model], label=model.upper())
        ax.fill_between(centers, np.maximum(1e-4, np.asarray(means)-spreads),
                        np.asarray(means)+spreads, color=COLORS[model], alpha=0.13, linewidth=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("unseen phase distance $\\zeta=kT\\,\\mathrm{dist}(c,\\mathcal{C}_{train})$")
    ax.set_ylabel("error normalized by initial amplitude")
    ax.set_title("B  Phase-distance scaling test")
    ax.grid(alpha=0.18, which="both")

    ax = axes[2]
    for model in ("unet", "fno"):
        means, spreads = [], []
        for mode in MODES:
            values = [r["initial_normalized_error"] for r in rows if r["model"] == model
                      and r["mode"] == mode and np.isclose(r["speed"], 1.0)]
            mean, sd = mean_sd(values); means.append(mean); spreads.append(sd)
        ax.plot(MODES, means, marker="o", ms=4, color=COLORS[model], label=model.upper())
        ax.fill_between(MODES, np.maximum(1e-4, np.asarray(means)-spreads),
                        np.asarray(means)+spreads, color=COLORS[model], alpha=0.13, linewidth=0)
    ax.axvline(TRAIN_MAX_MODE + 0.5, color="grey", ls="--", lw=1)
    ax.set_yscale("log")
    ax.set_xlabel("Fourier mode $k$")
    ax.set_ylabel("error normalized by initial amplitude")
    ax.set_title("C  Spectral-support boundary")
    ax.grid(alpha=0.18, which="both")
    figure.tight_layout()
    figure.savefig(output.with_suffix(".png"), dpi=260)
    figure.savefig(output.with_suffix(".pdf"))
    plt.close(figure)


def main() -> None:
    rows = evaluate()
    output_dir = ROOT / "results" / "mechanism"
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "wave_phase_probe.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    plot(rows, output_dir / "wave_phase_mechanism")
    print(f"wrote {len(rows)} probe rows")


if __name__ == "__main__":
    main()

"""Leakage-safe preparation of the public CFDBench cavity-flow task."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from typing import Iterable, Sequence

import numpy as np

from .datasets import save_dataset


PARAMETER_KEYS = ("vel_top", "density", "viscosity", "height", "width")
SUBSETS = ("prop", "bc", "geo")  # official repository order


@dataclass(frozen=True)
class CavityCase:
    subset: str
    case_id: str
    path: Path
    params: dict[str, float]

    @property
    def uid(self) -> str:
        return f"{self.subset}/{self.case_id}"


def discover_cases(root: Path, subsets: Sequence[str] = SUBSETS) -> list[CavityCase]:
    """Discover cases in the same subset order used by the official loader."""
    cases: list[CavityCase] = []
    for subset in subsets:
        if subset not in SUBSETS:
            raise ValueError(f"unknown cavity subset: {subset}")
        subset_dir = root / subset
        for path in sorted(subset_dir.glob("case*"), key=lambda p: int(p.name[4:])):
            params = json.loads((path / "case.json").read_text(encoding="utf-8"))
            cases.append(CavityCase(subset, path.name, path, params))
    if not cases:
        raise FileNotFoundError(f"no CFDBench cavity cases found under {root}")
    return cases


def official_case_split(root: Path, seed: int = 0) -> dict[str, list[CavityCase]]:
    """Reproduce CFDBench's shuffled case-level 80/10/10 split."""
    cases = discover_cases(root)
    random.Random(seed).shuffle(cases)
    n_train = round(0.8 * len(cases))
    n_dev = round(0.1 * len(cases))
    return {
        "train": cases[:n_train],
        "dev": cases[n_train:n_train + n_dev],
        "test": cases[n_train + n_dev:],
    }


def directional_coordinate(case: CavityCase) -> float:
    """Return the predeclared scalar coordinate for one physical shift axis."""
    p = case.params
    if case.subset == "bc":
        return float(p["vel_top"])
    if case.subset == "prop":
        reynolds = p["density"] * p["vel_top"] * p["height"] / p["viscosity"]
        return float(math.log10(reynolds))
    if case.subset == "geo":
        return float(abs(math.log2(p["height"] / p["width"])))
    raise ValueError(f"unknown cavity subset: {case.subset}")


def interval_distance(value: float, lower: float, upper: float) -> float:
    """Distance outside an interval, normalized by the training-support width."""
    if not lower < upper:
        raise ValueError("support interval must have positive width")
    if value < lower:
        return (lower - value) / (upper - lower)
    if value > upper:
        return (value - upper) / (upper - lower)
    return 0.0


def directional_case_split(
    root: Path,
    subset: str,
    lower_quantile: float = 0.2,
    upper_quantile: float = 0.8,
    dev_fraction: float = 0.2,
    seed: int = 0,
) -> tuple[dict[str, list[CavityCase]], tuple[float, float]]:
    """Train on the central support and reserve all extrapolative cases for test."""
    if not 0 <= lower_quantile < upper_quantile <= 1:
        raise ValueError("invalid support quantiles")
    cases = discover_cases(root, (subset,))
    coordinates = np.asarray([directional_coordinate(case) for case in cases])
    lower, upper = np.quantile(coordinates, [lower_quantile, upper_quantile])
    central = [case for case in cases if lower <= directional_coordinate(case) <= upper]
    extrapolative = [case for case in cases if case not in central]
    random.Random(seed).shuffle(central)
    n_dev = max(1, round(dev_fraction * len(central)))
    split = {"train": central[n_dev:], "dev": central[:n_dev], "test": extrapolative}
    if min(map(len, split.values())) == 0:
        raise ValueError(f"support split for {subset} produced an empty partition")
    return split, (float(lower), float(upper))


def transformed_parameters(case: CavityCase) -> np.ndarray:
    values = np.asarray([case.params[key] for key in PARAMETER_KEYS], dtype=np.float64)
    if np.any(values <= 0):
        raise ValueError(f"positive case parameters required in {case.uid}")
    return np.log10(values)


def fit_parameter_stats(cases: Iterable[CavityCase]) -> dict[str, list[float]]:
    matrix = np.stack([transformed_parameters(case) for case in cases])
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0)
    std[std < 1e-8] = 1.0
    return {"mean": mean.tolist(), "std": std.tolist(), "keys": list(PARAMETER_KEYS)}


def _selected_pair_indices(u: np.ndarray, v: np.ndarray, lid_speed: float,
                           max_pairs: int, stable_state_diff: float) -> np.ndarray:
    candidates: list[int] = []
    speed = np.sqrt((u / lid_speed) ** 2 + (v / lid_speed) ** 2)
    for index in range(len(speed) - 1):
        if np.mean(np.abs(speed[index + 1] - speed[index])) < stable_state_diff:
            break
        candidates.append(index)
    if not candidates:
        candidates = [0]
    if len(candidates) <= max_pairs:
        return np.asarray(candidates, dtype=int)
    return np.unique(np.linspace(0, len(candidates) - 1, max_pairs).round().astype(int))


def load_case_pairs(case: CavityCase, parameter_stats: dict[str, list[float]],
                    max_pairs: int = 24, stable_state_diff: float = 0.001,
                    delta_steps: int = 1) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Load balanced, nondimensional one-step pairs from a single case."""
    if delta_steps != 1:
        raise ValueError("the frozen cavity protocol uses one 0.1 s step")
    u = np.load(case.path / "u.npy", mmap_mode="r")
    v = np.load(case.path / "v.npy", mmap_mode="r")
    if u.shape != v.shape or u.ndim != 3 or u.shape[1:] != (64, 64):
        raise ValueError(f"unexpected velocity shape in {case.uid}: {u.shape}, {v.shape}")
    lid_speed = float(case.params["vel_top"])
    indices = _selected_pair_indices(u, v, lid_speed, max_pairs, stable_state_diff)
    normalized_params = (
        transformed_parameters(case) - np.asarray(parameter_stats["mean"])
    ) / np.asarray(parameter_stats["std"])
    parameter_fields = np.broadcast_to(normalized_params[:, None, None], (5, 64, 64))
    inputs, targets = [], []
    for index in indices:
        state = np.stack([u[index] / lid_speed, v[index] / lid_speed], axis=0)
        mask = np.ones((1, 64, 64), dtype=np.float64)
        inputs.append(np.concatenate([state, mask, parameter_fields], axis=0))
        targets.append(np.stack([
            u[index + delta_steps] / lid_speed,
            v[index + delta_steps] / lid_speed,
        ], axis=0))
    return np.asarray(inputs, dtype=np.float32), np.asarray(targets, dtype=np.float32), indices.tolist()


def prepare_split(
    cases: Sequence[CavityCase],
    output_prefix: Path,
    parameter_stats: dict[str, list[float]],
    support: tuple[float, float] | None,
    max_pairs: int,
    stable_state_diff: float,
    protocol: str,
    split_name: str,
) -> dict[str, str]:
    inputs, targets, records = [], [], []
    for case in cases:
        case_inputs, case_targets, frame_indices = load_case_pairs(
            case, parameter_stats, max_pairs=max_pairs,
            stable_state_diff=stable_state_diff,
        )
        distance = (interval_distance(directional_coordinate(case), *support)
                    if support is not None else None)
        inputs.append(case_inputs)
        targets.append(case_targets)
        records.extend({
            "case_uid": case.uid,
            "subset": case.subset,
            "frame_index": frame,
            "next_frame_index": frame + 1,
            "support_coordinate": directional_coordinate(case),
            "support_distance": distance,
        } for frame in frame_indices)
    arrays = {"input": np.concatenate(inputs), "target": np.concatenate(targets)}
    summary = {
        "source": "CFDBench interpolated cavity flow",
        "protocol": protocol,
        "split": split_name,
        "case_uids": [case.uid for case in cases],
        "cases": len(cases),
        "samples": len(arrays["input"]),
        "input_channels": ["u/U_lid", "v/U_lid", "mask", *PARAMETER_KEYS],
        "target_channels": ["u_next/U_lid", "v_next/U_lid"],
        "delta_time_seconds": 0.1,
        "max_pairs_per_case": max_pairs,
        "stable_state_diff": stable_state_diff,
        "parameter_stats": parameter_stats,
        "support": list(support) if support is not None else None,
        "case_level_split": True,
    }
    return save_dataset(output_prefix, arrays, records, summary)


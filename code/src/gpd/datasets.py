"""Prospective, support-aware dataset generation for the pilot systems."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .design import interval_support_distance, resolution_support_distance
from .physics.burgers import random_initial_condition, simulate_burgers
from .physics.darcy import lognormal_permeability, solve_darcy
from .physics.poisson import elliptical_domain, solve_reaction_poisson
from .physics.wave import random_wave_initial_condition, simulate_wave


def condition_grid(lower: float, upper: float, count: int) -> np.ndarray:
    """Interior condition grid; endpoints remain available for validation."""
    if count < 2 or not lower < upper:
        raise ValueError("condition grid needs count >= 2 and positive width")
    return np.linspace(lower, upper, count + 2, dtype=float)[1:-1]


def shifted_value(lower: float, upper: float, distance: float, direction: str) -> float:
    """Map standardized interval distance to a physical test value."""
    if distance < 0 or direction not in {"below", "above"}:
        raise ValueError("invalid support shift")
    if distance == 0:
        return 0.5 * (lower + upper)
    width = upper - lower
    return lower - distance * width if direction == "below" else upper + distance * width


def parameter_grid(lower: float, upper: float, count: int, scale: str) -> np.ndarray:
    if scale == "linear":
        return condition_grid(lower, upper, count)
    if scale == "log" and lower > 0:
        return np.exp(condition_grid(np.log(lower), np.log(upper), count))
    raise ValueError("parameter scale must be linear, or log with positive support")


def shifted_parameter(lower: float, upper: float, distance: float,
                      direction: str, scale: str) -> float:
    if scale == "linear":
        return shifted_value(lower, upper, distance, direction)
    if scale == "log" and lower > 0:
        return float(np.exp(shifted_value(np.log(lower), np.log(upper), distance, direction)))
    raise ValueError("parameter scale must be linear, or log with positive support")


def parameter_distance(value: float, lower: float, upper: float, scale: str) -> float:
    if scale == "linear":
        return interval_support_distance(value, lower, upper)
    if scale == "log" and min(value, lower, upper) > 0:
        return interval_support_distance(np.log(value), np.log(lower), np.log(upper))
    raise ValueError("parameter scale must be linear, or log with positive values")


def shifted_resolution(train_resolution: int, requested_distance: float) -> int:
    """Return an even grid size near the requested octave distance."""
    if requested_distance < 0:
        raise ValueError("resolution distance must be non-negative")
    raw = train_resolution * (2.0 ** requested_distance)
    resolution = max(8, int(round(raw / 2.0) * 2))
    return resolution


def generate_training_dataset(
    system: str,
    support: dict[str, Any],
    distinct_conditions: int,
    total_samples: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    if total_samples % distinct_conditions:
        raise ValueError("total_samples must be divisible by distinct_conditions")
    rng = np.random.default_rng(seed)
    repeats = total_samples // distinct_conditions
    if system == "burgers_1d":
        lower, upper = support["viscosity_support"]
        conditions = parameter_grid(lower, upper, distinct_conditions,
                                    support.get("parameter_scale", "linear"))
        arrays, records = _generate_burgers(
            support, conditions, repeats, rng, axis="train", requested_distance=0.0
        )
    elif system == "darcy_2d":
        lower, upper = support["log_permeability_std_support"]
        conditions = parameter_grid(lower, upper, distinct_conditions,
                                    support.get("parameter_scale", "linear"))
        arrays, records = _generate_darcy(
            support, conditions, repeats, rng, axis="train", requested_distance=0.0
        )
    elif system == "poisson_geometry_2d":
        lower, upper = support["reaction_support"]
        conditions = parameter_grid(lower, upper, distinct_conditions,
                                    support.get("parameter_scale", "linear"))
        arrays, records = _generate_poisson_geometry(
            support, conditions, repeats, rng, axis="train", requested_distance=0.0
        )
    elif system == "wave_1d":
        lower, upper = support["wave_speed_support"]
        conditions = parameter_grid(lower, upper, distinct_conditions,
                                    support.get("parameter_scale", "linear"))
        arrays, records = _generate_wave(
            support, conditions, repeats, rng, axis="train", requested_distance=0.0
        )
    else:
        raise ValueError(f"unknown system: {system}")
    summary = {
        "system": system,
        "kind": "training",
        "seed": seed,
        "distinct_conditions": distinct_conditions,
        "samples_per_condition": repeats,
        "total_samples": total_samples,
        "condition_values": conditions.tolist(),
        "support": support,
    }
    return arrays, records, summary


def generate_directional_training_dataset(
    system: str,
    support: dict[str, Any],
    condition_axis: str,
    distinct_conditions: int,
    total_samples: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    """Generate a training set varying only one named physical condition axis."""
    if total_samples % distinct_conditions:
        raise ValueError("total_samples must be divisible by distinct_conditions")
    rng = np.random.default_rng(seed)
    repeats = total_samples // distinct_conditions
    if system == "wave_1d":
        if condition_axis == "parameter":
            conditions = parameter_grid(*support["wave_speed_support"], distinct_conditions,
                                        support.get("parameter_scale", "linear"))
        elif condition_axis == "initial_condition":
            conditions = condition_grid(*support["ic_spectral_decay_support"], distinct_conditions)
        else:
            raise ValueError("wave directional axis must be parameter or initial_condition")
        arrays, records = _generate_directional_wave(
            support, condition_axis, conditions, repeats, rng
        )
    elif system == "poisson_geometry_2d":
        if condition_axis == "parameter":
            conditions = parameter_grid(*support["reaction_support"], distinct_conditions,
                                        support.get("parameter_scale", "linear"))
        elif condition_axis == "geometry":
            conditions = condition_grid(*support["aspect_ratio_support"], distinct_conditions)
        else:
            raise ValueError("Poisson directional axis must be parameter or geometry")
        arrays, records = _generate_directional_poisson(
            support, condition_axis, conditions, repeats, rng
        )
    else:
        raise ValueError("directional training is declared for wave_1d and poisson_geometry_2d")
    summary = {
        "system": system, "kind": "directional_training", "condition_axis": condition_axis,
        "seed": seed, "distinct_conditions": distinct_conditions,
        "samples_per_condition": repeats, "total_samples": total_samples,
        "condition_values": conditions.tolist(), "support": support,
        "nuisance_policy": "primary comparison axis fixed at midpoint; stochastic instance seeds retained",
    }
    return arrays, records, summary


def generate_evaluation_dataset(
    system: str,
    support: dict[str, Any],
    axis: str,
    requested_distance: float,
    samples: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    if system == "burgers_1d":
        viscosity = shifted_parameter(
            *support["viscosity_support"], requested_distance,
            support["parameter_direction"], support.get("parameter_scale", "linear"),
        ) if axis == "parameter" else np.mean(support["viscosity_support"])
        arrays, records = _generate_burgers(
            support, np.array([viscosity]), samples, rng, axis, requested_distance
        )
    elif system == "darcy_2d":
        log_std = shifted_parameter(
            *support["log_permeability_std_support"], requested_distance,
            support["parameter_direction"], support.get("parameter_scale", "linear"),
        ) if axis == "parameter" else np.mean(support["log_permeability_std_support"])
        arrays, records = _generate_darcy(
            support, np.array([log_std]), samples, rng, axis, requested_distance
        )
    elif system == "poisson_geometry_2d":
        reaction = shifted_parameter(
            *support["reaction_support"], requested_distance,
            support["parameter_direction"], support.get("parameter_scale", "linear"),
        ) if axis == "parameter" else np.mean(support["reaction_support"])
        arrays, records = _generate_poisson_geometry(
            support, np.array([reaction]), samples, rng, axis, requested_distance
        )
    elif system == "wave_1d":
        wave_speed = shifted_parameter(
            *support["wave_speed_support"], requested_distance,
            support["parameter_direction"], support.get("parameter_scale", "linear"),
        ) if axis == "parameter" else np.mean(support["wave_speed_support"])
        arrays, records = _generate_wave(
            support, np.array([wave_speed]), samples, rng, axis, requested_distance
        )
    else:
        raise ValueError(f"unknown system: {system}")
    actual = sorted({round(float(r["actual_support_distance"]), 8) for r in records})
    summary = {
        "system": system,
        "kind": "evaluation",
        "axis": axis,
        "requested_support_distance": requested_distance,
        "actual_support_distances": actual,
        "samples": samples,
        "seed": seed,
        "support": support,
        "split_intervention": "I4",
    }
    return arrays, records, summary


def generate_directional_evaluation_dataset(
    system: str,
    support: dict[str, Any],
    axis: str,
    requested_distance: float,
    samples: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    """Evaluate one shift while fixing the other primary condition at midpoint."""
    rng = np.random.default_rng(seed)
    if system == "wave_1d":
        arrays, records = _generate_controlled_wave_evaluation(
            support, axis, requested_distance, samples, rng
        )
    elif system == "poisson_geometry_2d":
        arrays, records = _generate_controlled_poisson_evaluation(
            support, axis, requested_distance, samples, rng
        )
    else:
        raise ValueError("controlled directional evaluation is declared for wave and Poisson")
    actual = sorted({round(float(r["actual_support_distance"]), 8) for r in records})
    summary = {
        "system": system, "kind": "directional_evaluation", "axis": axis,
        "requested_support_distance": requested_distance,
        "actual_support_distances": actual, "samples": samples, "seed": seed,
        "support": support, "split_intervention": "I4",
        "nuisance_policy": "other primary physical condition fixed at training-support midpoint",
    }
    return arrays, records, summary


def _generate_burgers(support, conditions, repeats, rng, axis, requested_distance):
    base_n = int(support["train_resolution"])
    n = shifted_resolution(base_n, requested_distance) if axis == "resolution" else base_n
    x_grid = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    decay_lower, decay_upper = support["ic_spectral_decay_support"]
    xs, ys, records = [], [], []
    for viscosity in conditions:
        for _ in range(repeats):
            sample_seed = int(rng.integers(0, 2**31 - 1))
            base_decay = float(rng.uniform(decay_lower, decay_upper))
            if axis == "initial_condition" and requested_distance > 0:
                decay = max(0.25, decay_lower - requested_distance * (decay_upper - decay_lower))
                max_mode = max(support["ic_train_max_mode"] + 1,
                               int(round(support["ic_train_max_mode"] * (1 + requested_distance))))
                actual_distance = interval_support_distance(decay, decay_lower, decay_upper)
            else:
                decay = base_decay
                max_mode = int(support["ic_train_max_mode"])
                actual_distance = 0.0
            initial = random_initial_condition(x_grid, sample_seed, max_mode=max_mode,
                                               spectral_decay=decay)
            _, trajectory = simulate_burgers(
                initial, float(viscosity), final_time=float(support["final_time"]), snapshots=2
            )
            if axis == "parameter":
                actual_distance = parameter_distance(
                    float(viscosity), *support["viscosity_support"],
                    support.get("parameter_scale", "linear")
                )
            elif axis == "resolution":
                actual_distance = resolution_support_distance(n, base_n)
            xs.append(np.stack([initial, np.full(n, viscosity)], axis=0))
            ys.append(trajectory[-1][None, :])
            records.append({
                "sample_seed": sample_seed, "viscosity": float(viscosity),
                "spectral_decay": float(decay), "max_mode": int(max_mode),
                "resolution": n, "axis": axis,
                "requested_support_distance": requested_distance,
                "actual_support_distance": float(actual_distance),
            })
    return {"input": np.asarray(xs, dtype=np.float32),
            "target": np.asarray(ys, dtype=np.float32)}, records


def _boundary_field(n: int, amplitude: float) -> np.ndarray:
    boundary = np.zeros((n, n), dtype=float)
    x = np.linspace(0.0, 1.0, n)
    boundary[:, -1] = amplitude * np.sin(np.pi * x)
    return boundary


def _generate_darcy(support, conditions, repeats, rng, axis, requested_distance):
    base_n = int(support["train_resolution"])
    n = shifted_resolution(base_n, requested_distance) if axis == "resolution" else base_n
    boundary_lower, boundary_upper = support["boundary_amplitude_support"]
    xs, ys, records = [], [], []
    for log_std in conditions:
        for _ in range(repeats):
            sample_seed = int(rng.integers(0, 2**31 - 1))
            if axis == "boundary_condition":
                amplitude = shifted_value(boundary_lower, boundary_upper,
                                          requested_distance, "above")
                actual_distance = interval_support_distance(amplitude, boundary_lower, boundary_upper)
            else:
                amplitude = float(rng.uniform(boundary_lower, boundary_upper))
                actual_distance = 0.0
            permeability = lognormal_permeability(
                n, sample_seed, modes=int(support["permeability_modes"]), log_std=float(log_std)
            )
            boundary = _boundary_field(n, amplitude)
            pressure, info = solve_darcy(permeability, source=1.0, boundary=boundary,
                                         tolerance=1e-7)
            if axis == "parameter":
                actual_distance = parameter_distance(
                    float(log_std), *support["log_permeability_std_support"],
                    support.get("parameter_scale", "linear")
                )
            elif axis == "resolution":
                actual_distance = resolution_support_distance(n, base_n)
            mask = np.zeros((n, n), dtype=float)
            mask[[0, -1], :] = 1.0
            mask[:, [0, -1]] = 1.0
            source = np.ones((n, n), dtype=float)
            xs.append(np.stack([permeability, source, boundary, mask], axis=0))
            ys.append(pressure[None, :, :])
            records.append({
                "sample_seed": sample_seed, "log_permeability_std": float(log_std),
                "boundary_amplitude": float(amplitude), "resolution": n,
                "solver_iterations": int(info["iterations"]), "axis": axis,
                "requested_support_distance": requested_distance,
                "actual_support_distance": float(actual_distance),
            })
    return {"input": np.asarray(xs, dtype=np.float32),
            "target": np.asarray(ys, dtype=np.float32)}, records


def _poisson_source(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, 1.0, n)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    source = np.ones((n, n), dtype=float)
    for _ in range(2):
        center_x, center_y = rng.uniform(0.15, 0.85, size=2)
        width = rng.uniform(0.06, 0.16)
        amplitude = rng.uniform(-0.5, 0.5)
        source += amplitude * np.exp(-((xx - center_x) ** 2 + (yy - center_y) ** 2) / width ** 2)
    return source


def _generate_poisson_geometry(support, conditions, repeats, rng, axis, requested_distance):
    base_n = int(support["train_resolution"])
    n = shifted_resolution(base_n, requested_distance) if axis == "resolution" else base_n
    aspect_lower, aspect_upper = support["aspect_ratio_support"]
    radius_lower, radius_upper = support["obstacle_radius_support"]
    xs, ys, records = [], [], []
    for reaction in conditions:
        for _ in range(repeats):
            sample_seed = int(rng.integers(0, 2**31 - 1))
            radius = float(rng.uniform(radius_lower, radius_upper))
            angle = float(rng.uniform(0.0, np.pi))
            if axis == "geometry":
                aspect_ratio = shifted_value(aspect_lower, aspect_upper,
                                             requested_distance, "above")
                actual_distance = interval_support_distance(
                    aspect_ratio, aspect_lower, aspect_upper
                )
            else:
                aspect_ratio = float(rng.uniform(aspect_lower, aspect_upper))
                actual_distance = 0.0
            active, level_set = elliptical_domain(n, radius, aspect_ratio, angle)
            source = _poisson_source(n, sample_seed)
            solution, info = solve_reaction_poisson(
                source, float(reaction), active, tolerance=1e-7
            )
            if axis == "parameter":
                actual_distance = parameter_distance(
                    float(reaction), *support["reaction_support"],
                    support.get("parameter_scale", "linear")
                )
            elif axis == "resolution":
                actual_distance = resolution_support_distance(n, base_n)
            reaction_field = np.full((n, n), reaction, dtype=float)
            xs.append(np.stack([
                source, active.astype(float), np.clip(level_set, -1.0, 1.0), reaction_field
            ], axis=0))
            ys.append(solution[None, :, :])
            records.append({
                "sample_seed": sample_seed, "reaction": float(reaction),
                "aspect_ratio": float(aspect_ratio), "obstacle_radius": radius,
                "obstacle_angle": angle, "resolution": n,
                "solver_iterations": int(info["iterations"]), "axis": axis,
                "requested_support_distance": requested_distance,
                "actual_support_distance": float(actual_distance),
            })
    return {"input": np.asarray(xs, dtype=np.float32),
            "target": np.asarray(ys, dtype=np.float32)}, records


def _generate_wave(support, conditions, repeats, rng, axis, requested_distance):
    base_n = int(support["train_resolution"])
    n = shifted_resolution(base_n, requested_distance) if axis == "resolution" else base_n
    x_grid = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    decay_lower, decay_upper = support["ic_spectral_decay_support"]
    xs, ys, records = [], [], []
    for wave_speed in conditions:
        for _ in range(repeats):
            sample_seed = int(rng.integers(0, 2**31 - 1))
            decay = float(rng.uniform(decay_lower, decay_upper))
            max_mode = int(support["ic_train_max_mode"])
            actual_distance = 0.0
            if axis == "initial_condition" and requested_distance > 0:
                decay = max(0.25, decay_lower - requested_distance * (decay_upper - decay_lower))
                max_mode = max(max_mode + 1, int(round(max_mode * (1 + requested_distance))))
                actual_distance = interval_support_distance(decay, decay_lower, decay_upper)
            initial = random_wave_initial_condition(
                x_grid, sample_seed, max_mode=max_mode, spectral_decay=decay
            )
            final = simulate_wave(initial, float(wave_speed), float(support["final_time"]))
            if axis == "parameter":
                actual_distance = parameter_distance(
                    float(wave_speed), *support["wave_speed_support"],
                    support.get("parameter_scale", "linear")
                )
            elif axis == "resolution":
                actual_distance = resolution_support_distance(n, base_n)
            xs.append(np.stack([initial, np.full(n, wave_speed)], axis=0))
            ys.append(final[None, :])
            records.append({
                "sample_seed": sample_seed, "wave_speed": float(wave_speed),
                "spectral_decay": decay, "max_mode": max_mode, "resolution": n,
                "axis": axis, "requested_support_distance": requested_distance,
                "actual_support_distance": float(actual_distance),
            })
    return {"input": np.asarray(xs, dtype=np.float32),
            "target": np.asarray(ys, dtype=np.float32)}, records


def _generate_directional_wave(support, condition_axis, conditions, repeats, rng):
    n = int(support["train_resolution"])
    x_grid = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    fixed_speed = float(np.mean(support["wave_speed_support"]))
    fixed_decay = float(np.mean(support["ic_spectral_decay_support"]))
    max_mode = int(support["ic_train_max_mode"])
    xs, ys, records = [], [], []
    for condition in conditions:
        for _ in range(repeats):
            sample_seed = int(rng.integers(0, 2**31 - 1))
            wave_speed = float(condition) if condition_axis == "parameter" else fixed_speed
            decay = float(condition) if condition_axis == "initial_condition" else fixed_decay
            initial = random_wave_initial_condition(
                x_grid, sample_seed, max_mode=max_mode, spectral_decay=decay
            )
            final = simulate_wave(initial, wave_speed, float(support["final_time"]))
            xs.append(np.stack([initial, np.full(n, wave_speed)], axis=0))
            ys.append(final[None, :])
            records.append({
                "sample_seed": sample_seed, "wave_speed": wave_speed,
                "spectral_decay": decay, "max_mode": max_mode, "resolution": n,
                "axis": f"train_{condition_axis}", "requested_support_distance": 0.0,
                "actual_support_distance": 0.0,
            })
    return {"input": np.asarray(xs, dtype=np.float32),
            "target": np.asarray(ys, dtype=np.float32)}, records


def _generate_directional_poisson(support, condition_axis, conditions, repeats, rng):
    n = int(support["train_resolution"])
    fixed_reaction = float(np.mean(support["reaction_support"]))
    fixed_aspect = float(np.mean(support["aspect_ratio_support"]))
    radius_lower, radius_upper = support["obstacle_radius_support"]
    xs, ys, records = [], [], []
    for condition in conditions:
        for _ in range(repeats):
            sample_seed = int(rng.integers(0, 2**31 - 1))
            reaction = float(condition) if condition_axis == "parameter" else fixed_reaction
            aspect = float(condition) if condition_axis == "geometry" else fixed_aspect
            radius = float(rng.uniform(radius_lower, radius_upper))
            angle = float(rng.uniform(0.0, np.pi))
            active, level_set = elliptical_domain(n, radius, aspect, angle)
            source = _poisson_source(n, sample_seed)
            solution, info = solve_reaction_poisson(source, reaction, active, tolerance=1e-7)
            xs.append(np.stack([
                source, active.astype(float), np.clip(level_set, -1.0, 1.0),
                np.full((n, n), reaction, dtype=float),
            ], axis=0))
            ys.append(solution[None, :, :])
            records.append({
                "sample_seed": sample_seed, "reaction": reaction,
                "aspect_ratio": aspect, "obstacle_radius": radius,
                "obstacle_angle": angle, "resolution": n,
                "solver_iterations": int(info["iterations"]),
                "axis": f"train_{condition_axis}", "requested_support_distance": 0.0,
                "actual_support_distance": 0.0,
            })
    return {"input": np.asarray(xs, dtype=np.float32),
            "target": np.asarray(ys, dtype=np.float32)}, records


def _generate_controlled_wave_evaluation(support, axis, requested_distance, samples, rng):
    base_n = int(support["train_resolution"])
    n = shifted_resolution(base_n, requested_distance) if axis == "resolution" else base_n
    x_grid = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    speed_lower, speed_upper = support["wave_speed_support"]
    decay_lower, decay_upper = support["ic_spectral_decay_support"]
    wave_speed = (shifted_parameter(speed_lower, speed_upper, requested_distance,
                                    support["parameter_direction"],
                                    support.get("parameter_scale", "linear"))
                  if axis == "parameter" else float(np.mean([speed_lower, speed_upper])))
    decay = float(np.mean([decay_lower, decay_upper]))
    max_mode = int(support["ic_train_max_mode"])
    if axis == "initial_condition" and requested_distance > 0:
        decay = max(0.25, decay_lower - requested_distance * (decay_upper - decay_lower))
        max_mode = max(max_mode + 1, int(round(max_mode * (1 + requested_distance))))
    xs, ys, records = [], [], []
    for _ in range(samples):
        sample_seed = int(rng.integers(0, 2**31 - 1))
        initial = random_wave_initial_condition(
            x_grid, sample_seed, max_mode=max_mode, spectral_decay=decay
        )
        final = simulate_wave(initial, wave_speed, float(support["final_time"]))
        if axis == "parameter":
            actual = parameter_distance(wave_speed, speed_lower, speed_upper,
                                        support.get("parameter_scale", "linear"))
        elif axis == "initial_condition":
            actual = interval_support_distance(decay, decay_lower, decay_upper)
        elif axis == "resolution":
            actual = resolution_support_distance(n, base_n)
        else:
            raise ValueError(f"unknown wave axis: {axis}")
        xs.append(np.stack([initial, np.full(n, wave_speed)], axis=0))
        ys.append(final[None, :])
        records.append({
            "sample_seed": sample_seed, "wave_speed": wave_speed,
            "spectral_decay": decay, "max_mode": max_mode, "resolution": n,
            "axis": axis, "requested_support_distance": requested_distance,
            "actual_support_distance": float(actual),
        })
    return {"input": np.asarray(xs, dtype=np.float32),
            "target": np.asarray(ys, dtype=np.float32)}, records


def _generate_controlled_poisson_evaluation(support, axis, requested_distance, samples, rng):
    base_n = int(support["train_resolution"])
    n = shifted_resolution(base_n, requested_distance) if axis == "resolution" else base_n
    reaction_lower, reaction_upper = support["reaction_support"]
    aspect_lower, aspect_upper = support["aspect_ratio_support"]
    reaction = (shifted_parameter(reaction_lower, reaction_upper, requested_distance,
                                  support["parameter_direction"],
                                  support.get("parameter_scale", "linear"))
                if axis == "parameter" else float(np.mean([reaction_lower, reaction_upper])))
    aspect = (shifted_value(aspect_lower, aspect_upper, requested_distance, "above")
              if axis == "geometry" else float(np.mean([aspect_lower, aspect_upper])))
    radius_lower, radius_upper = support["obstacle_radius_support"]
    xs, ys, records = [], [], []
    for _ in range(samples):
        sample_seed = int(rng.integers(0, 2**31 - 1))
        radius = float(rng.uniform(radius_lower, radius_upper))
        angle = float(rng.uniform(0.0, np.pi))
        active, level_set = elliptical_domain(n, radius, aspect, angle)
        source = _poisson_source(n, sample_seed)
        solution, info = solve_reaction_poisson(source, reaction, active, tolerance=1e-7)
        if axis == "parameter":
            actual = parameter_distance(reaction, reaction_lower, reaction_upper,
                                        support.get("parameter_scale", "linear"))
        elif axis == "geometry":
            actual = interval_support_distance(aspect, aspect_lower, aspect_upper)
        elif axis == "resolution":
            actual = resolution_support_distance(n, base_n)
        else:
            raise ValueError(f"unknown Poisson axis: {axis}")
        xs.append(np.stack([
            source, active.astype(float), np.clip(level_set, -1.0, 1.0),
            np.full((n, n), reaction, dtype=float),
        ], axis=0))
        ys.append(solution[None, :, :])
        records.append({
            "sample_seed": sample_seed, "reaction": reaction,
            "aspect_ratio": aspect, "obstacle_radius": radius,
            "obstacle_angle": angle, "resolution": n,
            "solver_iterations": int(info["iterations"]), "axis": axis,
            "requested_support_distance": requested_distance,
            "actual_support_distance": float(actual),
        })
    return {"input": np.asarray(xs, dtype=np.float32),
            "target": np.asarray(ys, dtype=np.float32)}, records


def save_dataset(
    output_prefix: Path,
    arrays: dict[str, np.ndarray],
    records: list[dict[str, Any]],
    summary: dict[str, Any],
) -> dict[str, str]:
    """Write compressed arrays, JSONL records, summary, and SHA-256 checksums."""
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    array_path = output_prefix.with_suffix(".npz")
    records_path = output_prefix.with_suffix(".jsonl")
    summary_path = output_prefix.with_suffix(".summary.json")
    np.savez_compressed(array_path, **arrays)
    records_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in records), encoding="utf-8"
    )
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    checksums = {path.name: _sha256(path) for path in (array_path, records_path, summary_path)}
    checksum_path = output_prefix.with_suffix(".sha256.json")
    checksum_path.write_text(json.dumps(checksums, indent=2, sort_keys=True), encoding="utf-8")
    return checksums


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

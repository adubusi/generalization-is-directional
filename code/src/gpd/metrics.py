"""Prospectively declared success and boundary summaries."""

from __future__ import annotations

import numpy as np


def generalization_success(
    ood_error: float,
    id_error: float,
    normalized_physics_residual: float,
    stable: bool,
    max_error_ratio: float = 2.0,
    max_physics_residual: float = 0.1,
) -> bool:
    if id_error <= 0:
        raise ValueError("id_error must be positive")
    return bool(
        ood_error / id_error <= max_error_ratio
        and normalized_physics_residual <= max_physics_residual
        and stable
    )


def empirical_critical_distance(distances, successes, target_probability: float = 0.8):
    """Largest observed distance meeting the empirical success target.

    This descriptive estimator is intended for smoke analyses. The final study
    will use a hierarchical probability model with boundary uncertainty.
    """
    d = np.asarray(distances, dtype=float)
    s = np.asarray(successes, dtype=float)
    if d.shape != s.shape or d.ndim != 1:
        raise ValueError("distances and successes must be equal-length vectors")
    if not 0 < target_probability <= 1:
        raise ValueError("target_probability must lie in (0, 1]")
    candidates = []
    for value in np.unique(d):
        probability = float(np.mean(s[d == value]))
        if probability >= target_probability:
            candidates.append(float(value))
    return max(candidates) if candidates else None


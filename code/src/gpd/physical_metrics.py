"""Physics-aware diagnostic metrics computed from model inputs and predictions."""

from __future__ import annotations

import numpy as np


def burgers_mass_violation(inputs: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Absolute periodic mean drift normalized by initial RMS amplitude."""
    initial = inputs[:, 0]
    final = prediction[:, 0]
    drift = np.abs(np.mean(final, axis=-1) - np.mean(initial, axis=-1))
    scale = np.sqrt(np.mean(initial ** 2, axis=-1)) + 1e-12
    return drift / scale


def darcy_normalized_residual(inputs: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Finite-volume residual of `-div(k grad p)=f`, normalized by source RMS."""
    k = inputs[:, 0]
    source = inputs[:, 1]
    p = prediction[:, 0]
    n = p.shape[-1]
    h2 = (1.0 / (n - 1)) ** 2
    kc = k[:, 1:-1, 1:-1]
    harmonic = lambda a, b: 2.0 * a * b / np.maximum(a + b, 1e-15)
    ae = harmonic(kc, k[:, 2:, 1:-1])
    aw = harmonic(kc, k[:, :-2, 1:-1])
    an = harmonic(kc, k[:, 1:-1, 2:])
    ass = harmonic(kc, k[:, 1:-1, :-2])
    discrete_lhs = (
        (ae + aw + an + ass) * p[:, 1:-1, 1:-1]
        - ae * p[:, 2:, 1:-1] - aw * p[:, :-2, 1:-1]
        - an * p[:, 1:-1, 2:] - ass * p[:, 1:-1, :-2]
    ) / h2
    residual = discrete_lhs - source[:, 1:-1, 1:-1]
    numerator = np.sqrt(np.mean(residual ** 2, axis=(1, 2)))
    denominator = np.sqrt(np.mean(source[:, 1:-1, 1:-1] ** 2, axis=(1, 2))) + 1e-12
    return numerator / denominator


def poisson_normalized_residual(inputs: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Masked residual of ``-laplace(u) + reaction*u = source``."""
    source = inputs[:, 0]
    active = inputs[:, 1] > 0.5
    reaction = inputs[:, 3]
    solution = prediction[:, 0]
    n = solution.shape[-1]
    h2 = (1.0 / (n - 1)) ** 2
    center = solution[:, 1:-1, 1:-1]
    lhs = (
        4.0 * center - solution[:, 2:, 1:-1] - solution[:, :-2, 1:-1]
        - solution[:, 1:-1, 2:] - solution[:, 1:-1, :-2]
    ) / h2 + reaction[:, 1:-1, 1:-1] * center
    mask = active[:, 1:-1, 1:-1]
    residual = (lhs - source[:, 1:-1, 1:-1]) * mask
    count = np.maximum(np.sum(mask, axis=(1, 2)), 1)
    numerator = np.sqrt(np.sum(residual ** 2, axis=(1, 2)) / count)
    denominator = np.sqrt(
        np.sum((source[:, 1:-1, 1:-1] * mask) ** 2, axis=(1, 2)) / count
    ) + 1e-12
    return numerator / denominator


def wave_mean_violation(inputs: np.ndarray, prediction: np.ndarray) -> np.ndarray:
    """Mean-displacement drift normalized by initial RMS amplitude."""
    initial = inputs[:, 0]
    final = prediction[:, 0]
    drift = np.abs(np.mean(final, axis=-1) - np.mean(initial, axis=-1))
    scale = np.sqrt(np.mean(initial ** 2, axis=-1)) + 1e-12
    return drift / scale


def relative_l2_per_sample(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    axes = tuple(range(1, prediction.ndim))
    numerator = np.sqrt(np.sum((prediction - target) ** 2, axis=axes))
    denominator = np.sqrt(np.sum(target ** 2, axis=axes)) + 1e-12
    return numerator / denominator

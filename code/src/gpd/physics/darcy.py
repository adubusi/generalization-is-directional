"""Finite-volume reference solver for 2D variable-coefficient Darcy flow."""

from __future__ import annotations

import numpy as np


def lognormal_permeability(
    resolution: int,
    seed: int,
    modes: int = 4,
    log_std: float = 0.5,
) -> np.ndarray:
    """Generate a smooth positive permeability field on the unit square."""
    if resolution < 8:
        raise ValueError("resolution must be at least 8")
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, resolution)
    xx, yy = np.meshgrid(x, x, indexing="ij")
    log_k = np.zeros_like(xx)
    for i in range(1, modes + 1):
        for j in range(1, modes + 1):
            weight = rng.normal() / (i * i + j * j)
            log_k += weight * np.cos(np.pi * i * xx) * np.cos(np.pi * j * yy)
    log_k /= max(float(np.std(log_k)), 1e-12)
    if log_std <= 0:
        raise ValueError("log_std must be positive")
    return np.exp(log_std * log_k)


def _harmonic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2.0 * a * b / np.maximum(a + b, 1e-15)


def solve_darcy(
    permeability: np.ndarray,
    source: float | np.ndarray = 1.0,
    boundary: float | np.ndarray = 0.0,
    tolerance: float = 1e-8,
    max_iterations: int = 50_000,
    relaxation: float = 0.8,
) -> tuple[np.ndarray, dict]:
    """Solve `-div(k grad p)=source` with zero Dirichlet boundaries."""
    k = np.asarray(permeability, dtype=float)
    if k.ndim != 2 or k.shape[0] != k.shape[1] or k.shape[0] < 8:
        raise ValueError("permeability must be a square 2D array of size >= 8")
    if np.any(k <= 0) or not 0 < relaxation <= 1:
        raise ValueError("permeability must be positive and relaxation in (0, 1]")
    n = k.shape[0]
    h2 = (1.0 / (n - 1)) ** 2
    rhs = np.broadcast_to(np.asarray(source, dtype=float), k.shape)
    boundary_values = np.broadcast_to(np.asarray(boundary, dtype=float), k.shape)
    p = np.zeros_like(k)
    p[0, :] = boundary_values[0, :]
    p[-1, :] = boundary_values[-1, :]
    p[:, 0] = boundary_values[:, 0]
    p[:, -1] = boundary_values[:, -1]
    kc = k[1:-1, 1:-1]
    ae = _harmonic(kc, k[2:, 1:-1])
    aw = _harmonic(kc, k[:-2, 1:-1])
    an = _harmonic(kc, k[1:-1, 2:])
    ass = _harmonic(kc, k[1:-1, :-2])
    ap = ae + aw + an + ass
    converged = False
    update = float("inf")
    for iteration in range(1, max_iterations + 1):
        candidate = (
            ae * p[2:, 1:-1]
            + aw * p[:-2, 1:-1]
            + an * p[1:-1, 2:]
            + ass * p[1:-1, :-2]
            + h2 * rhs[1:-1, 1:-1]
        ) / ap
        old = p[1:-1, 1:-1].copy()
        p[1:-1, 1:-1] = (1.0 - relaxation) * old + relaxation * candidate
        update = float(np.max(np.abs(p[1:-1, 1:-1] - old)))
        if update < tolerance:
            converged = True
            break
    info = {"converged": converged, "iterations": iteration, "max_update": update}
    if not converged:
        raise RuntimeError(f"Darcy solver did not converge: {info}")
    return p, info

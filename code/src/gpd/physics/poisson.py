"""Finite-difference solver for reaction--Poisson equations on masked domains."""

from __future__ import annotations

import numpy as np


def elliptical_domain(
    resolution: int,
    radius: float,
    aspect_ratio: float,
    angle: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return active mask and ellipse level set on the unit square."""
    if resolution < 8 or radius <= 0 or aspect_ratio <= 0:
        raise ValueError("invalid elliptical-domain configuration")
    grid = np.linspace(0.0, 1.0, resolution)
    xx, yy = np.meshgrid(grid, grid, indexing="ij")
    cosine, sine = np.cos(angle), np.sin(angle)
    xr = cosine * (xx - 0.5) + sine * (yy - 0.5)
    yr = -sine * (xx - 0.5) + cosine * (yy - 0.5)
    semi_x = radius * np.sqrt(aspect_ratio)
    semi_y = radius / np.sqrt(aspect_ratio)
    level_set = np.sqrt((xr / semi_x) ** 2 + (yr / semi_y) ** 2) - 1.0
    active = level_set > 0.0
    active[[0, -1], :] = False
    active[:, [0, -1]] = False
    return active, level_set


def solve_reaction_poisson(
    source: np.ndarray,
    reaction: float,
    active_domain: np.ndarray,
    tolerance: float = 1e-7,
    max_iterations: int = 50_000,
    relaxation: float = 0.9,
) -> tuple[np.ndarray, dict]:
    """Solve ``-laplace(u) + reaction*u = source`` with zero Dirichlet data."""
    rhs = np.asarray(source, dtype=float)
    active = np.asarray(active_domain, dtype=bool).copy()
    if rhs.ndim != 2 or rhs.shape[0] != rhs.shape[1] or rhs.shape[0] < 8:
        raise ValueError("source must be a square 2D array of size >= 8")
    if active.shape != rhs.shape or reaction < 0 or not 0 < relaxation <= 1:
        raise ValueError("invalid mask, reaction, or relaxation")
    active[[0, -1], :] = False
    active[:, [0, -1]] = False
    h2 = (1.0 / (rhs.shape[0] - 1)) ** 2
    denominator = 4.0 + h2 * reaction
    solution = np.zeros_like(rhs)
    converged = False
    update = float("inf")
    interior_active = active[1:-1, 1:-1]
    for iteration in range(1, max_iterations + 1):
        candidate = (
            solution[2:, 1:-1] + solution[:-2, 1:-1]
            + solution[1:-1, 2:] + solution[1:-1, :-2]
            + h2 * rhs[1:-1, 1:-1]
        ) / denominator
        old = solution[1:-1, 1:-1].copy()
        updated = (1.0 - relaxation) * old + relaxation * candidate
        solution[1:-1, 1:-1] = np.where(interior_active, updated, 0.0)
        update = float(np.max(np.abs(solution[1:-1, 1:-1] - old)))
        if update < tolerance:
            converged = True
            break
    info = {"converged": converged, "iterations": iteration, "max_update": update}
    if not converged:
        raise RuntimeError(f"reaction--Poisson solver did not converge: {info}")
    return solution, info

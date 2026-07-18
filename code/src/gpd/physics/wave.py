"""Exact spectral reference solver for the periodic one-dimensional wave equation."""

from __future__ import annotations

import numpy as np


def random_wave_initial_condition(
    x: np.ndarray,
    seed: int,
    max_mode: int = 6,
    spectral_decay: float = 2.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    initial = np.zeros_like(x, dtype=float)
    for mode in range(1, max_mode + 1):
        amplitude = rng.normal() / mode ** spectral_decay
        phase = rng.uniform(0.0, 2.0 * np.pi)
        initial += amplitude * np.sin(mode * x + phase)
    return initial / max(float(np.max(np.abs(initial))), 1e-12)


def simulate_wave(
    initial_displacement: np.ndarray,
    wave_speed: float,
    final_time: float = 0.75,
) -> np.ndarray:
    """Solve ``u_tt = c^2 u_xx`` with zero initial velocity."""
    initial = np.asarray(initial_displacement, dtype=float)
    if initial.ndim != 1 or initial.size < 8 or wave_speed <= 0 or final_time <= 0:
        raise ValueError("invalid wave solver configuration")
    wavenumbers = np.fft.fftfreq(initial.size, d=1.0 / initial.size)
    evolved = np.fft.fft(initial) * np.cos(wave_speed * np.abs(wavenumbers) * final_time)
    solution = np.fft.ifft(evolved).real
    if not np.all(np.isfinite(solution)):
        raise FloatingPointError("wave solution became non-finite")
    return solution

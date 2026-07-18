"""Pseudo-spectral reference solver for periodic 1D viscous Burgers flow."""

from __future__ import annotations

import numpy as np


def random_initial_condition(
    x: np.ndarray,
    seed: int,
    max_mode: int = 4,
    spectral_decay: float = 1.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = np.zeros_like(x, dtype=float)
    for mode in range(1, max_mode + 1):
        amplitude = rng.normal() / (mode ** spectral_decay)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        u += amplitude * np.sin(mode * x + phase)
    scale = max(np.max(np.abs(u)), 1e-12)
    return u / scale


def _rhs(u: np.ndarray, viscosity: float, wavenumbers: np.ndarray, dealias: np.ndarray) -> np.ndarray:
    u_hat = np.fft.fft(u)
    u_hat = u_hat * dealias
    u_x = np.fft.ifft(1j * wavenumbers * u_hat).real
    u_xx = np.fft.ifft(-(wavenumbers ** 2) * u_hat).real
    return -u * u_x + viscosity * u_xx


def simulate_burgers(
    initial: np.ndarray,
    viscosity: float,
    final_time: float = 0.5,
    snapshots: int = 11,
    cfl: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate `u_t + u u_x = viscosity u_xx` on `[0, 2*pi)`.

    Returns snapshot times and an array with shape `(snapshots, resolution)`.
    """
    u = np.asarray(initial, dtype=float).copy()
    n = u.size
    if n < 8 or snapshots < 2 or viscosity <= 0 or final_time <= 0:
        raise ValueError("invalid Burgers solver configuration")
    dx = 2.0 * np.pi / n
    k = np.fft.fftfreq(n, d=1.0 / n)
    dealias = np.abs(k) <= n / 3
    targets = np.linspace(0.0, final_time, snapshots)
    output = np.empty((snapshots, n), dtype=float)
    output[0] = u
    time = 0.0
    for index, target in enumerate(targets[1:], start=1):
        while time < target - 1e-14:
            advective_dt = cfl * dx / max(float(np.max(np.abs(u))), 1e-8)
            diffusive_dt = cfl / max(viscosity * (n / 2) ** 2, 1e-8)
            dt = min(advective_dt, diffusive_dt, target - time)
            k1 = _rhs(u, viscosity, k, dealias)
            k2 = _rhs(u + 0.5 * dt * k1, viscosity, k, dealias)
            k3 = _rhs(u + 0.5 * dt * k2, viscosity, k, dealias)
            k4 = _rhs(u + dt * k3, viscosity, k, dealias)
            u += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
            time += dt
        output[index] = u
    if not np.all(np.isfinite(output)):
        raise FloatingPointError("Burgers integration became non-finite")
    return targets, output

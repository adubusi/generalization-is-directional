"""Run cheap deterministic checks and save no research results."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gpd.physics import (  # noqa: E402
    simulate_burgers, simulate_wave, solve_darcy, solve_reaction_poisson,
)
from gpd.physics.burgers import random_initial_condition  # noqa: E402
from gpd.physics.darcy import lognormal_permeability  # noqa: E402
from gpd.physics.poisson import elliptical_domain  # noqa: E402
from gpd.physics.wave import random_wave_initial_condition  # noqa: E402


def main() -> None:
    n = 64
    x = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    initial = random_initial_condition(x, seed=0)
    times, trajectory = simulate_burgers(initial, viscosity=0.05, final_time=0.1, snapshots=3)
    permeability = lognormal_permeability(24, seed=0)
    pressure, info = solve_darcy(permeability, tolerance=1e-7)
    active, _ = elliptical_domain(32, radius=0.15, aspect_ratio=1.2, angle=0.4)
    poisson, poisson_info = solve_reaction_poisson(np.ones((32, 32)), 1.0, active)
    wave_initial = random_wave_initial_condition(x, seed=0)
    wave_final = simulate_wave(wave_initial, wave_speed=1.0, final_time=0.5)
    print(
        f"Burgers OK: shape={trajectory.shape}, times={times.tolist()}, "
        f"finite={np.all(np.isfinite(trajectory))}"
    )
    print(
        f"Darcy OK: shape={pressure.shape}, max_pressure={pressure.max():.6f}, "
        f"iterations={info['iterations']}"
    )
    print(
        f"Poisson geometry OK: shape={poisson.shape}, max={poisson.max():.6f}, "
        f"iterations={poisson_info['iterations']}"
    )
    print(f"Wave OK: shape={wave_final.shape}, finite={np.all(np.isfinite(wave_final))}")


if __name__ == "__main__":
    main()

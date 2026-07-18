import unittest

import numpy as np

from gpd.physics.burgers import simulate_burgers
from gpd.physics.darcy import solve_darcy
from gpd.physics.poisson import elliptical_domain, solve_reaction_poisson
from gpd.physics.wave import simulate_wave


class PhysicsTests(unittest.TestCase):
    def test_burgers_preserves_constant_state(self):
        initial = np.full(32, 0.25)
        _, trajectory = simulate_burgers(initial, viscosity=0.05, final_time=0.05, snapshots=3)
        self.assertTrue(np.allclose(trajectory, initial))

    def test_darcy_constant_medium_is_symmetric_and_positive(self):
        pressure, info = solve_darcy(np.ones((16, 16)), tolerance=1e-7)
        self.assertTrue(info["converged"])
        self.assertGreater(pressure.max(), 0)
        self.assertTrue(np.allclose(pressure, pressure[::-1, :], atol=2e-5))
        self.assertTrue(np.allclose(pressure, pressure[:, ::-1], atol=2e-5))

    def test_poisson_masked_solution_is_positive_and_zero_in_obstacle(self):
        active, _ = elliptical_domain(20, radius=0.16, aspect_ratio=1.0)
        solution, info = solve_reaction_poisson(np.ones((20, 20)), 1.0, active)
        self.assertTrue(info["converged"])
        self.assertGreater(solution.max(), 0.0)
        self.assertTrue(np.all(solution[~active] == 0.0))
        self.assertTrue(np.allclose(solution, solution[::-1, :], atol=2e-5))

    def test_wave_constant_state_is_preserved(self):
        initial = np.full(32, 0.25)
        final = simulate_wave(initial, wave_speed=1.0, final_time=0.5)
        self.assertTrue(np.allclose(final, initial))


if __name__ == "__main__":
    unittest.main()

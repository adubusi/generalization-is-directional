import unittest

import numpy as np

from gpd.physical_metrics import (
    burgers_mass_violation,
    poisson_normalized_residual,
    relative_l2_per_sample,
    wave_mean_violation,
)
from gpd.physics.poisson import elliptical_domain, solve_reaction_poisson
from gpd.physics.wave import simulate_wave


class PhysicalMetricTests(unittest.TestCase):
    def test_burgers_constant_offset_is_detected(self):
        inputs = np.zeros((1, 2, 8), dtype=float)
        inputs[:, 0] = np.linspace(-1, 1, 8)
        prediction = inputs[:, :1].copy() + 0.2
        self.assertGreater(burgers_mass_violation(inputs, prediction)[0], 0)

    def test_relative_l2_is_zero_for_exact_prediction(self):
        target = np.ones((2, 1, 8), dtype=float)
        self.assertTrue(np.allclose(relative_l2_per_sample(target, target), 0))

    def test_poisson_reference_has_small_discrete_residual(self):
        active, level_set = elliptical_domain(16, 0.15, 1.2, 0.3)
        source = np.ones((16, 16))
        solution, _ = solve_reaction_poisson(source, 1.0, active)
        inputs = np.stack([
            source, active.astype(float), np.clip(level_set, -1, 1), np.ones((16, 16))
        ])[None]
        self.assertLess(poisson_normalized_residual(inputs, solution[None, None])[0], 1e-3)

    def test_wave_reference_preserves_mean(self):
        initial = np.sin(np.linspace(0, 2 * np.pi, 32, endpoint=False))
        final = simulate_wave(initial, 1.0, 0.5)
        inputs = np.stack([initial, np.ones_like(initial)])[None]
        self.assertLess(wave_mean_violation(inputs, final[None, None])[0], 1e-10)


if __name__ == "__main__":
    unittest.main()

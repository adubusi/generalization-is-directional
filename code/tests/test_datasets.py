import unittest

from gpd.datasets import (
    generate_directional_training_dataset,
    generate_directional_evaluation_dataset,
    generate_evaluation_dataset,
    generate_training_dataset,
    shifted_resolution,
    shifted_value,
)


BURGERS_SUPPORT = {
    "train_resolution": 32,
    "final_time": 0.02,
    "viscosity_support": [0.03, 0.07],
    "ic_spectral_decay_support": [1.5, 2.5],
    "ic_train_max_mode": 4,
    "parameter_direction": "below",
    "parameter_scale": "log",
}

DARcy_SUPPORT = {
    "train_resolution": 12,
    "log_permeability_std_support": [0.3, 0.7],
    "boundary_amplitude_support": [-0.1, 0.1],
    "permeability_modes": 2,
    "parameter_direction": "above",
    "parameter_scale": "linear",
}

POISSON_SUPPORT = {
    "train_resolution": 16,
    "reaction_support": [0.5, 2.0],
    "aspect_ratio_support": [0.75, 1.25],
    "obstacle_radius_support": [0.12, 0.18],
    "parameter_direction": "above",
    "parameter_scale": "linear",
}

WAVE_SUPPORT = {
    "train_resolution": 32,
    "final_time": 0.1,
    "wave_speed_support": [0.8, 1.2],
    "ic_spectral_decay_support": [1.5, 2.5],
    "ic_train_max_mode": 4,
    "parameter_direction": "above",
    "parameter_scale": "linear",
}


class DatasetTests(unittest.TestCase):
    def test_shift_mapping(self):
        self.assertAlmostEqual(shifted_value(0.03, 0.07, 0.5, "below"), 0.01)
        self.assertEqual(shifted_resolution(64, 1.0), 128)

    def test_burgers_balanced_training_shape(self):
        arrays, records, summary = generate_training_dataset(
            "burgers_1d", BURGERS_SUPPORT, distinct_conditions=2, total_samples=4, seed=0
        )
        self.assertEqual(arrays["input"].shape, (4, 2, 32))
        self.assertEqual(arrays["target"].shape, (4, 1, 32))
        self.assertEqual(len(set(r["viscosity"] for r in records)), 2)
        self.assertEqual(summary["samples_per_condition"], 2)

    def test_darcy_boundary_shift_is_excluded(self):
        arrays, records, _ = generate_evaluation_dataset(
            "darcy_2d", DARcy_SUPPORT, axis="boundary_condition",
            requested_distance=0.5, samples=1, seed=0
        )
        self.assertEqual(arrays["input"].shape, (1, 4, 12, 12))
        self.assertAlmostEqual(records[0]["actual_support_distance"], 0.5)
        self.assertGreater(records[0]["boundary_amplitude"], 0.1)

    def test_poisson_geometry_shift_is_excluded(self):
        arrays, records, _ = generate_evaluation_dataset(
            "poisson_geometry_2d", POISSON_SUPPORT, axis="geometry",
            requested_distance=0.5, samples=1, seed=0
        )
        self.assertEqual(arrays["input"].shape, (1, 4, 16, 16))
        self.assertEqual(arrays["target"].shape, (1, 1, 16, 16))
        self.assertAlmostEqual(records[0]["actual_support_distance"], 0.5)
        self.assertGreater(records[0]["aspect_ratio"], 1.25)

    def test_wave_training_is_balanced(self):
        arrays, records, summary = generate_training_dataset(
            "wave_1d", WAVE_SUPPORT, distinct_conditions=2, total_samples=4, seed=0
        )
        self.assertEqual(arrays["input"].shape, (4, 2, 32))
        self.assertEqual(arrays["target"].shape, (4, 1, 32))
        self.assertEqual(len(set(r["wave_speed"] for r in records)), 2)
        self.assertEqual(summary["samples_per_condition"], 2)

    def test_wave_directional_training_fixes_nuisance_axis(self):
        arrays, records, summary = generate_directional_training_dataset(
            "wave_1d", WAVE_SUPPORT, "initial_condition", 2, 4, seed=0
        )
        self.assertEqual(arrays["input"].shape, (4, 2, 32))
        self.assertEqual(len(set(r["spectral_decay"] for r in records)), 2)
        self.assertEqual(len(set(r["wave_speed"] for r in records)), 1)
        self.assertEqual(summary["condition_axis"], "initial_condition")

    def test_poisson_directional_training_fixes_reaction(self):
        arrays, records, _ = generate_directional_training_dataset(
            "poisson_geometry_2d", POISSON_SUPPORT, "geometry", 2, 4, seed=0
        )
        self.assertEqual(arrays["input"].shape, (4, 4, 16, 16))
        self.assertEqual(len(set(r["aspect_ratio"] for r in records)), 2)
        self.assertEqual(len(set(r["reaction"] for r in records)), 1)

    def test_controlled_wave_parameter_shift_fixes_spectrum(self):
        _, records, _ = generate_directional_evaluation_dataset(
            "wave_1d", WAVE_SUPPORT, "parameter", 0.5, 3, seed=0
        )
        self.assertEqual(len(set(r["spectral_decay"] for r in records)), 1)
        self.assertTrue(all(r["actual_support_distance"] == 0.5 for r in records))

    def test_controlled_poisson_geometry_shift_fixes_reaction(self):
        _, records, _ = generate_directional_evaluation_dataset(
            "poisson_geometry_2d", POISSON_SUPPORT, "geometry", 0.5, 2, seed=0
        )
        self.assertEqual(len(set(r["reaction"] for r in records)), 1)
        self.assertTrue(all(r["actual_support_distance"] == 0.5 for r in records))


if __name__ == "__main__":
    unittest.main()

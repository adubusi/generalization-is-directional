import unittest

from gpd.metrics import empirical_critical_distance, generalization_success


class MetricTests(unittest.TestCase):
    def test_success_rule_and_boundary(self):
        self.assertTrue(generalization_success(0.15, 0.1, 0.05, True))
        self.assertFalse(generalization_success(0.25, 0.1, 0.05, True))
        boundary = empirical_critical_distance(
            [0, 0, 0.5, 0.5, 1, 1],
            [1, 1, 1, 1, 0, 0],
            target_probability=0.8,
        )
        self.assertEqual(boundary, 0.5)


if __name__ == "__main__":
    unittest.main()

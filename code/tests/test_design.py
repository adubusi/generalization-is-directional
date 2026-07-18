import unittest

from gpd.design import balanced_allocation, interval_support_distance, resolution_support_distance


class DesignTests(unittest.TestCase):
    def test_balanced_allocation(self):
        allocation = balanced_allocation(96, 16)
        self.assertEqual(allocation.samples_per_condition, 6)

    def test_unbalanced_allocation_rejected(self):
        with self.assertRaises(ValueError):
            balanced_allocation(95, 16)

    def test_support_distances(self):
        self.assertEqual(interval_support_distance(0.5, 0.0, 1.0), 0.0)
        self.assertEqual(interval_support_distance(1.5, 0.0, 1.0), 0.5)
        self.assertEqual(resolution_support_distance(256, 64), 2.0)


if __name__ == "__main__":
    unittest.main()

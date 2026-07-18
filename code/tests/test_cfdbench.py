import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from gpd.cfdbench import (
    directional_case_split,
    discover_cases,
    fit_parameter_stats,
    interval_distance,
    load_case_pairs,
    official_case_split,
)


class CFDBenchTests(unittest.TestCase):
    def _case(self, root: Path, subset: str, case_id: int, vel: float,
              density: float = 1.0, viscosity: float = 1e-3,
              height: float = 0.01, width: float = 0.01):
        path = root / subset / f"case{case_id:04d}"
        path.mkdir(parents=True)
        params = {"vel_top": vel, "density": density, "viscosity": viscosity,
                  "height": height, "width": width, "rotated": height < width}
        (path / "case.json").write_text(json.dumps(params), encoding="utf-8")
        base = np.linspace(0, vel, 64 * 64).reshape(64, 64)
        u = np.stack([base * factor for factor in (0.0, 0.5, 0.8, 1.0)])
        v = -0.1 * u
        np.save(path / "u.npy", u)
        np.save(path / "v.npy", v)

    def test_official_split_is_case_level_and_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for subset in ("prop", "bc", "geo"):
                for index in range(10):
                    self._case(root, subset, index, index + 1)
            first = official_case_split(root, seed=0)
            second = official_case_split(root, seed=0)
            self.assertEqual({k: [c.uid for c in v] for k, v in first.items()},
                             {k: [c.uid for c in v] for k, v in second.items()})
            sets = [set(c.uid for c in first[name]) for name in ("train", "dev", "test")]
            self.assertTrue(sets[0].isdisjoint(sets[1] | sets[2]))
            self.assertEqual([len(first[k]) for k in ("train", "dev", "test")], [24, 3, 3])

    def test_directional_split_reserves_extrapolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for index in range(20):
                self._case(root, "bc", index, index + 1)
            split, support = directional_case_split(root, "bc", seed=3)
            self.assertTrue(all(interval_distance(c.params["vel_top"], *support) == 0
                                for c in split["train"] + split["dev"]))
            self.assertTrue(all(interval_distance(c.params["vel_top"], *support) > 0
                                for c in split["test"]))

    def test_pairs_are_balanced_and_nondimensional(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._case(root, "bc", 0, 10)
            case = discover_cases(root, ("bc",))[0]
            stats = fit_parameter_stats([case])
            x, y, indices = load_case_pairs(case, stats, max_pairs=2,
                                             stable_state_diff=0.0)
            self.assertEqual(x.shape, (2, 8, 64, 64))
            self.assertEqual(y.shape, (2, 2, 64, 64))
            self.assertEqual(len(indices), 2)
            self.assertLessEqual(float(np.max(np.abs(x[:, :2]))), 1.0)
            self.assertTrue(np.allclose(x[:, 2], 1.0))


if __name__ == "__main__":
    unittest.main()


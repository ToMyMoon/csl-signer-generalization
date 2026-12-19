import unittest
from types import SimpleNamespace as Point
import numpy as np
from src.features.landmark_quality import pack_landmarks


class LandmarkTests(unittest.TestCase):
    def test_missing_is_nan_and_false(self):
        result = pack_landmarks([], 2, 21)
        self.assertEqual(result["xyz"].shape, (2, 21, 3))
        self.assertEqual(result["xyz"].dtype, np.float32)
        self.assertTrue(np.isnan(result["xyz"]).all())
        self.assertFalse(result["usable"].any())
        self.assertFalse(result["detected"].any())

    def test_visibility_bounds_and_nonfinite(self):
        points = [Point(x=x, y=.5, z=0., visibility=v, presence=1.)
                  for x, v in ((.5, .9), (.5, .1), (1.2, .9), (float("nan"), .9))]
        result = pack_landmarks([points], 1, 4, .5, .5)
        np.testing.assert_array_equal(result["usable"], [[True, False, False, False]])
        self.assertAlmostEqual(result["xyz"][0, 2, 0], 1.2)

    def test_invalid_counts_rejected(self):
        with self.assertRaises(ValueError):
            pack_landmarks([[]], 1, 33)
        with self.assertRaises(ValueError):
            pack_landmarks([[], []], 1, 33)


if __name__ == "__main__":
    unittest.main()

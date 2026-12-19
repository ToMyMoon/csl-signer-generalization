import unittest

import numpy as np

from scripts.run_development_supplement import centered, subset
from scripts.probe_development_signers import linear_probe, targets


class SupplementTests(unittest.TestCase):
    def test_probe_holds_out_words_and_matches_signers(self):
        samples = [dict(signer_id=str(i), class_id=str(j)) for i in range(2) for j in range(20)]
        settings = dict(negative_control_seed=1, word_folds=5, word_seed=2)
        people, labels, control, groups = targets(samples, settings, 1)
        self.assertEqual(people, ["0", "1"])
        np.testing.assert_array_equal(groups[:20], groups[20:])
        np.testing.assert_array_equal(control[:20], -control[20:])
        self.assertEqual(np.bincount(groups).tolist(), [8]*5)
        features = np.column_stack((labels, np.ones(len(labels))))
        self.assertEqual(linear_probe(features, labels, groups, .1)["accuracy"], 1)
        self.assertEqual(linear_probe(features[:, 1:], labels, groups, .1)["accuracy"], .5)
        with self.assertRaises(ValueError):
            targets(samples[:-1], settings, 1)

    def test_balanced_complementary_groups(self):
        samples = [dict(signer_id=str(i), class_id=str(j)) for i in range(6) for j in range(10)]
        for arm in ("three", "rotating"):
            halves = [subset(samples, arm, half, 1234, 1) for half in (0, 1)]
            self.assertCountEqual(halves[0]+halves[1], samples)
            for group in halves:
                self.assertEqual(len(group), 30)
                people = {s["signer_id"] for s in group}
                self.assertEqual(len(people), 3 if arm == "three" else 6)
                for person in people:
                    self.assertEqual(sum(s["signer_id"] == person for s in group), 30//len(people))
                for j in range(10):
                    self.assertEqual(sum(s["class_id"] == str(j) for s in group), 3)

    def test_centering_keeps_missing_points_zero(self):
        xyz = np.full((1, 2, 21, 3), .5, np.float32)
        mask = np.ones(xyz.shape[:-1], bool)
        xyz[..., 9, 0] += .25
        mask[..., 10] = False
        xyz[..., 10, :] = 0
        sample = dict(hand_xyz=xyz, hand_mask=mask)
        result = centered(sample, .25)["hand_xyz"]
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue((result[..., 9, 0] == 1).all())
        self.assertFalse(result[..., [0, 10], :].any())
        self.assertTrue((xyz[..., 0, :] == .5).all())

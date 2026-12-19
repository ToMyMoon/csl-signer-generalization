import unittest

import numpy as np
import torch

from scripts.analyze_region_diagnostics import pool, rank_stats, select_pairs, accuracy
from scripts.stress_region_diagnostics import substitute


class DiagnosticChecks(unittest.TestCase):
    def test_mean_substitution_respects_masks_and_slots(self):
        x = torch.zeros(1,3,198)
        x[0,0,126:147] = 1
        x[0,1,147:168] = 1
        x[0,0,183] = 1
        mean = torch.arange(30).view(2,15).float()
        y = substitute(x, mean)
        self.assertTrue(torch.equal(x[...,:168],y[...,:168]))
        self.assertTrue(torch.equal(y[0,0,168:183],mean[0]))
        self.assertTrue(torch.equal(y[0,1,183:],mean[1]))
        self.assertTrue(torch.equal(x[0,0,183:],y[0,0,183:]))
        self.assertTrue(torch.equal(x[0,2],y[0,2]))

    def test_pool_missing_and_empty_bins(self):
        x = np.array([[1.], [99.], [5.], [0.]])
        full, parts = pool(x, np.array([True, False, True, False]), np.array([3,1]), 3)
        np.testing.assert_allclose(parts[0,:,0], [1,3,5])
        self.assertEqual(full[0,0], 3.)
        self.assertTrue(np.isnan(parts[1]).all())

    def test_rank_excludes_missing_and_halves_ties(self):
        d = np.array([[[1.,1.,3.],[4.,3.,2.],[3.,1.,np.nan]]])
        scores = rank_stats(d)
        self.assertEqual(scores["n"], 2)
        self.assertAlmostEqual(scores["rank"], .625)
        self.assertAlmostEqual(scores["match"], .25)
        self.assertAlmostEqual(scores["ratio"], 2./2.5)

    def test_training_pairs(self):
        rng = np.random.default_rng(4)
        centers = rng.normal(size=(6,15,2))
        shape = rng.normal(size=(6,15,12))
        path = np.tile(centers,3)+rng.normal(size=(6,15,6))
        plan = dict(min_people=4, neighbors=10, per_group=3, bins=3)
        pairs = select_pairs({"e1": (None,shape), "e3": (centers,path)}, plan)
        for i in range(15):
            rows = [r for r in pairs if r[0] == i]
            self.assertEqual(len({r[1] for r in rows}), 6)
            self.assertNotIn(i, [r[1] for r in rows])
            self.assertLessEqual(max(r[-1] for r in rows if r[2]=="near"),
                                 min(r[-1] for r in rows if r[2]=="far"))

    def test_accuracy_in_signer_major_order(self):
        scores = np.tile(np.eye(6), (2,1))
        self.assertEqual(accuracy(scores)["top1"], 1.)
        self.assertEqual(accuracy(scores)["top5"], 1.)

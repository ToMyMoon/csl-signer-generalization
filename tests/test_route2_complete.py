"""Independent validation of the development inputs and condition matrix."""
import unittest

import numpy as np
import torch

from scripts import run_route2_complete as suite
from src.features.motion_and_interpolation import build_non_region_motion_features
from src.features.representations import position_representation
from scripts.temporal_inputs import Study


class TestRoute2Complete(unittest.TestCase):
    def test_only_specified_factors_change(self):
        plan = suite.read_config(suite.CONFIG)
        conditions = plan["conditions"]
        self.assertEqual(len(conditions),10)
        self.assertEqual(plan["seeds"],[0,1,2])
        self.assertEqual(plan["folds"],[1,2,3,4])
        self.assertEqual(plan["epoch"],50)
        for name in ("e6","e7","e8"):
            base = conditions["s7_base_"+name]
            motion = conditions["s7_full_"+name]
            self.assertEqual({**base,"features":"enriched_motion"},motion)
        for name in ("noregion","e3","e4_g4","e7","e8"):
            a,b = (conditions["s7_full_"+k] for k in ("e6",name))
            for key in a:
                if key!="region":
                    self.assertEqual(a[key],b[key])

    def test_mapped_cache_matches_fresh_features_without_labels(self):
        plan = suite.read_config(suite.CONFIG)
        root = suite.output_path(plan["output"])
        if not (root/"manifest.json").exists():
            self.skipTest("Optional local training cache missing")
        suite.init_worker(root)
        env = suite.ENV
        suite.validate(env)
        study = Study(suite.ROOT/plan["temporal_study"])
        ids = np.array([env.split(i,"val")[j] for i in (4,1,2,3) for j in (0,41,211,399)])
        raw = {k:v[ids] for k,v in study.raw.items() if k!="target"}
        x,proc = build_non_region_motion_features(raw)
        torch.testing.assert_close(x,env.enriched_non_region[ids])
        for name,mode in (("e3","e3_body"),("e4_g4","e4_grid")):
            expected = position_representation(plan["positions"][name]).transform(proc)[...,168:]
            actual = env.position_inputs[mode][ids]
            torch.testing.assert_close(actual[...,:expected.size(-1)],expected)
        for name,spec in plan["conditions"].items():
            with self.subTest(name=name):
                model = suite.trainer.build_condition_model(spec,200,0)
                seq,mask,target,_ = suite.trainer.assemble_input(env,model,spec,ids)
                expected = x if spec["features"]=="enriched_motion" else study.shape[ids]
                torch.testing.assert_close(seq[...,:expected.size(2)],expected[:,:seq.size(1)])
                self.assertTrue(torch.equal(target,study.raw["target"][ids]))
                self.assertFalse(bool(seq[~mask].count_nonzero()))
                if model.encoder is not None:
                    landmarks = proc if spec["features"]=="enriched_motion" else raw
                    with torch.no_grad():
                        full = model.encoder.region_vectors(landmarks).flatten(2)
                    torch.testing.assert_close(seq[...,-30:],full[:,:seq.size(1)],atol=2e-5,rtol=1e-4)

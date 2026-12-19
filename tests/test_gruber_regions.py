import json
from pathlib import Path
import unittest

import torch

from src.features.gruber_regions import GruberRegionEncoder, REGIONS, RECTANGLES, hard_scores, hand_representatives
from tests.test_position_representations import example


PROBE = Path(__file__).resolve().parents[1]/"outputs/gruber_code_reading_20261026/probe_results.json"


def mouth_example():
    """Specify the same synthetic points and isolated regions as the upstream probe."""
    b = example()
    b = {k: v.to(torch.float64) if v.dtype == torch.float32 else v for k,v in b.items()}
    b["pose_xyz"][...,11,:2] = torch.tensor([.7,.5],dtype=torch.float64)
    b["pose_xyz"][...,12,:2] = torch.tensor([.3,.5],dtype=torch.float64)
    b["face_xy"] = torch.tensor([.5,.30],dtype=torch.float64).expand(1,3,10,2).clone()
    b["face_xy"][...,3,1] = .35
    b["face_mask"] = torch.ones((1,3,10),dtype=torch.bool)
    b["hand_xyz"][...,0,:2] = torch.tensor([.475,.30],dtype=torch.float64)
    b["hand_xyz"][...,1,:2] = torch.tensor([.525,.32],dtype=torch.float64)
    b["hand_xyz"][...,8,:2] = torch.tensor([.5,.30],dtype=torch.float64)
    b["hand_xyz"][...,2:8,:2] = torch.tensor([.5,.31],dtype=torch.float64)
    b["hand_xyz"][...,9:,:2] = torch.tensor([.5,.31],dtype=torch.float64)
    return b


def isolated(model, b):
    g = model.geometry(b)
    mask = torch.zeros_like(g["rect_ok"])
    mask[...,RECTANGLES.index("mouth")] = True
    mask[...,RECTANGLES.index("lower_face")] = True
    g.update(rect_ok=mask, arm_ok=torch.zeros_like(g["arm_ok"]))
    return g


class GruberRegionTests(unittest.TestCase):
    def test_upstream_mouth_and_lower_face_probe(self):
        ref = json.loads(PROBE.read_text(encoding="utf-8"))
        b = mouth_example()
        model = GruberRegionEncoder()
        geometry = isolated(model,b)
        self.assertAlmostEqual(float(geometry["half"][0,0,0,0]),ref["H"],delta=1e-6)
        output = model.score_geometry(geometry,b["time_mask"])[0,0,0]
        for region, score in ref["normalized"].items():
            self.assertAlmostEqual(float(output[REGIONS.index(region)]),score,delta=1e-6)
        mouth = RECTANGLES.index("mouth")
        for j,y in enumerate((.32,.320001)):
            c,h = geometry["centers"][0,0,0,0,mouth],geometry["half"][0,0,mouth]
            point = torch.tensor([.5,y],dtype=torch.float64)
            inside = bool(((point>=c-h)&(point<=c+h)).all())
            score = 1-torch.linalg.vector_norm(point-c)/geometry["radius"][0,0,mouth]
            expect = ref["boundary"][("edge","outside")[j]]
            self.assertEqual(inside,expect["inside"])
            self.assertAlmostEqual(float(score),expect["score_before_gate"],delta=1e-6)

    def test_upstream_zero_weight_patch_and_unobserved_hand(self):
        ref = json.loads(PROBE.read_text(encoding="utf-8"))
        mask = torch.eye(2,dtype=torch.bool)
        raw = hard_scores(mask,torch.tensor([[.4,0.],[0.,.8]]),torch.tensor([0.,1.]))
        self.assertAlmostEqual(float((raw/raw.sum())[0]),ref["zero_weight_patch"]["region_A"],delta=1e-6)
        self.assertAlmostEqual(float((raw/raw.sum())[1]),ref["zero_weight_patch"]["region_B"],delta=1e-6)
        b = mouth_example()
        b["hand_mask"].zero_()
        v = GruberRegionEncoder().region_vectors(b)
        self.assertTrue((v[...,0]==ref["no_region"]["neutral_space"]).all())
        self.assertFalse(v[...,1:].any())

    def test_smooth_tends_to_hard_away_from_boundary(self):
        b = mouth_example()
        hard, smooth = GruberRegionEncoder(),GruberRegionEncoder(smooth=True,softness=.001)
        x,y = [q.score_geometry(isolated(q,b),b["time_mask"]) for q in (hard,smooth)]
        torch.testing.assert_close(x,y,atol=1e-6,rtol=0)

    def test_frozen_geometry_has_useful_finite_gradients(self):
        b = mouth_example()
        model=GruberRegionEncoder(smooth=True)
        self.assertEqual(list(model.parameters()),[])
        model.half_extents.requires_grad_()
        model.offsets.requires_grad_()
        regions=model.score_geometry(isolated(model,b),b["time_mask"])
        regions[...,REGIONS.index("mouth")].sum().backward()
        for buffer in (model.half_extents,model.offsets):
            self.assertTrue(torch.isfinite(buffer.grad).all())
            self.assertGreater(float(buffer.grad.abs().sum()),0.)

    def test_degenerate_geometry_and_face_mask(self):
        for smooth in (False,True):
            b=mouth_example()
            b["face_mask"][:,0] = False
            b["face_xy"][:,0] = torch.nan
            b["pose_xyz"][:,1,11] = b["pose_xyz"][:,1,12]
            b["time_mask"][:,2] = False
            result=GruberRegionEncoder(smooth=smooth).region_vectors(b)
            self.assertTrue(torch.isfinite(result).all())
            self.assertFalse(result[:,0,...,:8].any())
            self.assertFalse(result[:,1:].any())
            self.assertFalse(result[...,REGIONS.index("waist")].any())

    def test_pointing_uses_tip_without_reassigning_missing_points(self):
        b = mouth_example()
        b["hand_xyz"][...,8,0] = .55
        b["hand_xyz"][...,5,0] = .475
        _,valid,weights,_,_ = hand_representatives(b,1e-8)
        self.assertTrue(valid.all())
        self.assertEqual(weights[0,0,0].tolist(),[0.,1.])
        b["hand_mask"][...,8] = False
        _,valid,weights,_,_ = hand_representatives(b,1e-8)
        self.assertFalse(valid[...,1].any())
        self.assertEqual(weights[0,0,0].tolist(),[.5,.5])

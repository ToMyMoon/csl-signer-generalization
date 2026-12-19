import unittest

import torch
from torch.nn import functional as F

from scripts.audit_temporal_gradients import frame_gradients
from scripts.temporal_inputs import windows, gate, position
from src.features.gruber_regions import RegionSequenceModel
from src.models.sequence_gru import SequenceGRU
from tests.test_gruber_regions import mouth_example
from tests.test_learnable_regions import encoder


class TemporalTests(unittest.TestCase):
    def test_matched_center_and_partition(self):
        full = torch.tensor([[1,1,1,1,1,0],[1,1,1,1,1,1],[1,1,1,0,0,0]], dtype=torch.bool)
        inside = torch.tensor([[0,0,0,1,1,0],[0,1,1,0,0,0],[1,1,1,0,0,0]], dtype=torch.bool)
        parts = windows(full,inside)
        self.assertEqual(parts["center"].int().tolist(),[[0,1,1,0,0,0],[0,0,1,1,0,0],[1,1,1,0,0,0]])
        torch.testing.assert_close(parts["pre"].int()+inside+parts["post"], full.int())
        self.assertEqual(parts["post"].sum(1).tolist(),[0,3,0])
        self.assertEqual(parts["pre"].sum(1).tolist(),[3,1,0])

    def test_reject_broken_intervals(self):
        valid = torch.tensor([[True, True, True, False]])
        for bad in [[0,0,0,0],[1,0,1,0],[0,0,1,1]]:
            with self.assertRaises(ValueError):
                windows(valid,torch.tensor([bad],dtype=torch.bool))

    def test_stop_keeps_backbone_gradient(self):
        x = torch.arange(6,dtype=torch.float32).view(1,3,2).requires_grad_()
        keep = torch.tensor([[False, True, False]])
        w = torch.tensor([2.,3.],requires_grad=True)
        z = gate(x,keep,True)
        torch.testing.assert_close(z,x)
        dx,dw = torch.autograd.grad((z*w).sum(),(x,w))
        torch.testing.assert_close(dw,x.sum((0,1)))
        torch.testing.assert_close(dx,w.detach()*keep[...,None])
        torch.testing.assert_close(gate(x,keep,False),x*keep[...,None])

    def test_frame_derivatives_with_missing_landmarks_and_padding(self):
        torch.manual_seed(42)
        model = RegionSequenceModel(encoder(),SequenceGRU(198,3,8,1,False,0,"mean_over_real_frames"))
        b = {k:torch.cat((v,v),0).to(torch.float32 if v.dtype.is_floating_point else v.dtype)
             for k,v in mouth_example().items()}
        b["hand_mask"][0,0] = False
        b["hand_xyz"][0,0] = torch.nan
        b["time_mask"][1,-1] = False
        b["shape"] = model.encoder(b)[...,:168].detach()
        b["target"] = torch.tensor([0,1])
        parts,direct = frame_gradients(model,b)
        self.assertEqual(tuple(parts.shape),(2,3,62))
        torch.testing.assert_close(parts.sum((0,1)),direct,atol=1e-7,rtol=1e-5)
        self.assertGreater(float(direct.norm()),0.)
        self.assertFalse(parts[1,-1].any() or parts[0,0].any())
        # A separate backward pass with only t=1 attached checks frame attribution.
        keep = torch.tensor([[False,True,False]]).expand(2,3)
        z = gate(position(model,b),keep,True)
        y = model.backbone(torch.cat((b["shape"],z),-1),b["time_mask"])
        grad = torch.autograd.grad(F.cross_entropy(y,b["target"]),tuple(model.encoder.parameters()))
        torch.testing.assert_close(torch.cat([g.flatten() for g in grad]),parts[:,1].sum(0),
                                   atol=1e-7,rtol=1e-5)

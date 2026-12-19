from io import BytesIO
import unittest

import torch

from src.features.gruber_regions import GruberRegionEncoder, RegionSequenceModel
from src.features.learnable_regions import LearnableRegionEncoder
from src.models.sequence_gru import SequenceGRU
from src.training.baseline import build_formal_optimizer
from tests.test_gruber_regions import mouth_example


def encoder(sym=.1):
    return LearnableRegionEncoder(offset_limit_h=.75,axis_scale_limit=2,lambda_prior=.01,lambda_sym=sym)


class LearnableRegionTests(unittest.TestCase):
    def test_zero_initialization_exact_to_fixed_regions(self):
        batch = mouth_example()
        fixed = GruberRegionEncoder(smooth=True)(batch)
        for sym in (0.,.1):
            torch.testing.assert_close(encoder(sym)(batch),fixed,atol=0,rtol=0)

    def test_tanh_bounds_at_extreme_values(self):
        model = encoder()
        with torch.no_grad():
            model.single_raw.fill_(1000)
            model.paired_raw.fill_(-1000)
            model.other_log_raw.fill_(1000)
            model.arm_log_raw.fill_(-1000)
        offsets,half,arm = model.learned_ratios()
        self.assertLessEqual(float((offsets-model.offsets).abs().max().detach()),.75)
        factors = half/model.half_extents[:,None]
        self.assertGreaterEqual(float(factors.min().detach()),.5-1e-8)
        self.assertLessEqual(float(factors.max().detach()),2+1e-8)
        self.assertAlmostEqual(float((arm/model.arm_radius).detach()),.5,places=7)

    def test_mirroring_sides_swaps_outputs_with_mirrored_parameters(self):
        model, mirror = encoder(),encoder()
        original = mouth_example()
        # Shift hands away from the tie line so side selections have unique matches.
        original["hand_xyz"][:,:,0,:,0] -= .12
        original["hand_xyz"][:,:,1,:,0] += .06
        original["face_xy"][...,4:,:] += torch.tensor([[-.10,0.],[.10,0.],[-.05,0.],[-.06,0.],[.06,0.],[.05,0.]])
        flipped = {k:v.clone() for k,v in original.items()}
        with torch.no_grad():
            model.paired_raw[0,0] = torch.tensor([.25,-.30,-.1,.3])
            model.paired_raw[0,1] = torch.tensor([-.31,.09,.25,-.08])
            model.paired_raw[-1,0,0] = .30
            model.single_raw[:,0] = .19
            mirror.load_state_dict(model.state_dict())
            mirror.paired_raw.copy_(model.paired_raw.flip(1))
            mirror.single_raw[:,0].neg_()
        flipped["hand_xyz"] = flipped["hand_xyz"].flip(2)
        flipped["hand_xyz"][...,0] = 1-flipped["hand_xyz"][...,0]
        flipped["hand_mask"] = flipped["hand_mask"].flip(2)
        for a,b in ((11,12),(13,14),(15,16)):
            flipped["pose_xyz"][...,[a,b],:] = original["pose_xyz"][...,[b,a],:]
            flipped["pose_mask"][...,[a,b]] = original["pose_mask"][...,[b,a]]
        flipped["pose_xyz"][...,0] = 1-flipped["pose_xyz"][...,0]
        order = [0,1,2,3,5,4,9,8,7,6]
        flipped["face_xy"] = flipped["face_xy"][...,order,:]
        flipped["face_xy"][...,0] = 1-flipped["face_xy"][...,0]
        flipped["face_mask"] = flipped["face_mask"][...,order]
        # Only the regional output should match after reflection. S retains orientation.
        torch.testing.assert_close(model.region_vectors(original).flip(2),mirror.region_vectors(flipped),
                                   atol=1e-7,rtol=1e-6)

    def test_equal_bilateral_parameters_have_zero_symmetry_penalty(self):
        model=encoder()
        with torch.no_grad():
            model.paired_raw.fill_(.3)
        prior,sym = model.regularizers()
        self.assertGreater(float(prior.detach()),0)
        self.assertEqual(float(sym.detach()),0)
        with torch.no_grad():
            model.paired_raw[0,0,0] = -.3
        self.assertGreater(float(model.regularizers()[1].detach()),0)

    def test_optimizer_updates_geometry_and_checkpoint_is_exact(self):
        torch.manual_seed(0)
        def create():
            return RegionSequenceModel(encoder(),SequenceGRU(198,3,8,1,False,0,"mean_over_real_frames"))
        model=create()
        config={"training":{"learning_rate":.003,"weight_decay":.01}}
        optimizer=build_formal_optimizer(model,config)
        self.assertEqual([g["weight_decay"] for g in optimizer.param_groups],[.01,0.])
        self.assertEqual([g["lr"] for g in optimizer.param_groups],[.003,.003])
        batch={k:v.float() if v.is_floating_point() else v for k,v in mouth_example().items()}
        loss=torch.nn.functional.cross_entropy(model(batch),torch.tensor([1]))+sum(model.encoder.regularizers())
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        optimizer.step()
        self.assertGreater(float(model.encoder.single_raw.detach().abs().sum()),0)
        f=BytesIO()
        torch.save({"model_state":model.state_dict()},f)
        f.seek(0)
        restored=create()
        restored.load_state_dict(torch.load(f,weights_only=True)["model_state"])
        torch.testing.assert_close(model(batch),restored(batch),atol=0,rtol=0)

    def test_missing_geometry_is_finite_at_extreme_parameters(self):
        batch = mouth_example()
        batch["face_xy"][:]=torch.nan
        batch["face_mask"][:]=False
        batch["pose_xyz"][...,11:13,:]=0
        batch["hand_mask"][:,:,0]=False
        model = encoder()
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(-20)
        features=model(batch)
        self.assertTrue(torch.isfinite(features).all())
        features.sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

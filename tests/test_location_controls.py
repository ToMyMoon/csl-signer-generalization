import unittest

import torch

from src.features.location_controls import interpolate_face, suppress_neutral, activity_masks, rescore


class LocationChecks(unittest.TestCase):
    def test_interpolation_is_bounded_and_independent(self):
        mask = torch.tensor([[0,1,0,0,1,0,0,0,0,1,0],[1,0,1,1,1,1,0,0,0,1,1]],dtype=torch.bool)
        face = torch.zeros(2,11,10,2)
        face[0,4] = .9
        face[1,0] = .8
        b = dict(face_mask=mask[...,None].expand(-1,-1,10),face_xy=face,
                 time_mask=torch.ones_like(mask))
        result, changed = interpolate_face(b,3)
        self.assertEqual(changed.nonzero().tolist(),[[0,2],[0,3],[1,1],[1,6],[1,7],[1,8]])
        torch.testing.assert_close(result["face_xy"][0,2], torch.full((10,2),.3))
        torch.testing.assert_close(result["face_xy"][1,1], torch.full((10,2),.4))
        self.assertFalse(b["face_mask"][0,2].any())
        self.assertFalse(b["face_xy"][0,2].any())

    def test_neutral_keeps_zeros_and_preserves_total(self):
        x = torch.tensor([[.9,.1,0.],[0.,0.,0.],[1.,0.,0.]])
        y = suppress_neutral(x, torch.tensor([True,False,False]),.05)
        self.assertTrue(y[0,1]>y[0,0])
        torch.testing.assert_close(y.sum(-1), x.sum(-1))
        torch.testing.assert_close(y[1:], x[1:])

    def test_span_bridges_missing_frames_and_excludes_padding(self):
        b = dict(time_mask=torch.tensor([[1,1,1,1,1,0],[1,1,1,0,0,0]],dtype=torch.bool),
                 pose_xyz=torch.zeros(2,6,33,3))
        b["pose_xyz"][:,:,11,0] = 2.
        g = dict(hand_ok=torch.zeros(2,6,2,dtype=torch.bool),body_ok=b["time_mask"],
                 points=torch.zeros(2,6,2,2,2))
        g["hand_ok"][0,[1,3],0] = True
        g["hand_ok"][1,0,1] = True
        hand, span, _ = activity_masks(b,g,1.8,2)
        self.assertEqual(hand.tolist(),[[True,False],[True,True]])
        self.assertEqual(span.int().tolist(),[[0,1,1,1,0,0],[1,1,1,0,0,0]])

    def test_only_active_point_changes_competition(self):
        v = torch.zeros(1,1,2,15)
        v[0,0,0,[0,2,3]] = torch.tensor([.2,.4,.4])
        g = dict(point_ok=torch.ones(1,1,2,2,dtype=torch.bool),
                 weights=torch.tensor([[[[0.,1.],[0.,1.]]]]),
                 points=torch.zeros(1,1,2,2,2),centers=torch.zeros(1,1,2,2,12,2),
                 half=torch.full((1,1,12,2),.3),rect_ok=torch.ones(1,1,2,12,dtype=torch.bool))
        g["centers"][0,0,0,1,2,0] = .2
        g["points"][0,0,1,1] = 1.
        y, hit = rescore(v,g,torch.ones(1,1),dict(sigma_h=.3))
        self.assertGreater(float(y[0,0,0,2]),float(y[0,0,0,3]))
        self.assertEqual(hit.tolist(),[[[True,False]]])
        torch.testing.assert_close(y.sum(-1),v.sum(-1))
        torch.testing.assert_close(y[...,0],v[...,0])
        self.assertTrue(torch.isfinite(y).all())

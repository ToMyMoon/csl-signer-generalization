"""Check independent hand validity and both axes for velocity and acceleration."""
import unittest
import torch
from src.features.motion_and_interpolation import build_non_region_motion_features


class TestMotionAxes(unittest.TestCase):
    def test_one_visible_hand(self):
        for h in (0, 1):
            with self.subTest(hand=h):
                xyz = torch.zeros(1, 3, 2, 21, 3)
                xyz[:, :, h, 9, 0] = 0.125
                xyz[:, :, h, :, :2] += torch.tensor([[0., 0.], [.125, .25], [.375, .625]])[:, None]
                seen = torch.zeros(1, 3, 2, 21, dtype=torch.bool)
                seen[:, :, h] = True
                pose = torch.zeros(1, 3, 33, 3)
                pose[:, :, 11, 0] = 1.
                raw = dict(hand_xyz=xyz, hand_mask=seen, pose_xyz=pose,
                           pose_mask=torch.ones(1, 3, 33, dtype=torch.bool),
                           time_mask=torch.ones(1, 3, dtype=torch.bool))
                x, _ = build_non_region_motion_features(raw)
                velocity = x[0, :, 306:310].reshape(3, 2, 2)
                acceleration = x[0, :, 314:318].reshape(3, 2, 2)
                expected = torch.tensor([[0., 0.], [.125, .25], [.25, .375]])
                torch.testing.assert_close(velocity[:, h], expected)
                torch.testing.assert_close(acceleration[2, h], torch.tensor([.125, .125]))
                self.assertEqual(velocity[:, 1-h].count_nonzero().item(), 0)
                self.assertEqual(acceleration[:, 1-h].count_nonzero().item(), 0)

    def test_other_hand_disappears(self):
        xyz = torch.zeros(1, 4, 2, 21, 3)
        xyz[:, :, :, 9, 0] = .125
        xyz[:, :, :, :, :2] += .25
        seen = torch.ones(1, 4, 2, 21, dtype=torch.bool)
        seen[:, 2:, 1] = False
        pose = torch.zeros(1, 4, 33, 3)
        pose[:, :, 11, 0] = 1.
        raw = dict(hand_xyz=xyz, hand_mask=seen, pose_xyz=pose,
                   pose_mask=torch.ones(1, 4, 33, dtype=torch.bool),
                   time_mask=torch.ones(1, 4, dtype=torch.bool))
        x, _ = build_non_region_motion_features(raw)
        self.assertEqual(x[..., 306:312].count_nonzero().item(), 0)
        self.assertEqual(x[..., 314:318].count_nonzero().item(), 0)

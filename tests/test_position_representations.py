import unittest

import torch

from scripts.audit_position_range import POSITION_CONFIG, audit, read_frozen_backbone
from src.features.representations import body_centers, hand_shape, image_centers, position_grid, representation_for
from src.training.baseline import ProtocolData, batches, read_config


def example():
    hand = torch.tensor([0.3, 0.4, 0.0]).expand(1, 3, 2, 21, 3).clone()
    hand[..., 9, :] += torch.tensor([0.05, 0.0, -0.01])
    hand[..., 8, :] += torch.tensor([0.025, -0.03, -0.02])
    pose = torch.zeros((1, 3, 33, 3))
    pose[..., 11, :2] = torch.tensor([0.2, 0.3])
    pose[..., 12, :2] = torch.tensor([0.6, 0.3])
    return dict(hand_xyz=hand, hand_mask=torch.ones(hand.shape[:-1], dtype=torch.bool),
                pose_xyz=pose, pose_mask=torch.ones(pose.shape[:-1], dtype=torch.bool),
                time_mask=torch.ones((1, 3), dtype=torch.bool))


class PositionRepresentationTests(unittest.TestCase):
    def rep(self, mode, batch):
        return representation_for({"name": mode}).transform(batch)

    def test_translation_and_scaling(self):
        initial = example()
        shift = torch.tensor([0.15, 0.12, 0.0])
        changed = dict(initial, hand_xyz=initial["hand_xyz"] * .7 + shift, pose_xyz=initial["pose_xyz"] * .7 + shift)
        for name in ("e1_hand_shape", "e3_shape_body_pos"):
            torch.testing.assert_close(self.rep(name, changed), self.rep(name, initial), atol=2e-6, rtol=0)
        e2 = "e2_shape_image_pos"
        c = self.rep(e2, initial)[:, :, 168:172].reshape(1, 3, 2, 2)
        d = self.rep(e2, changed)[:, :, 168:172].reshape(1, 3, 2, 2)
        torch.testing.assert_close(d, c*.7+shift[:2])
        self.assertFalse(torch.allclose(c, d))

    def test_local_shape_rotation_and_moving_only_one_hand(self):
        b = example()
        baseline = self.rep("e1_hand_shape", b)
        moved = b["hand_xyz"].clone()
        moved[..., 0, :, :] += torch.tensor([.12, -.04, 0.])
        torch.testing.assert_close(self.rep("e1_hand_shape", dict(b, hand_xyz=moved)), baseline, atol=1e-6, rtol=0)
        wrist = moved[..., :1, :]
        delta = moved - wrist
        rotated = torch.stack((-delta[..., 1], delta[..., 0], delta[..., 2]), dim=-1) + wrist
        s = self.rep("e1_hand_shape", dict(b, hand_xyz=rotated))[..., :126].reshape(1, 3, 2, 21, 3)
        torch.testing.assert_close(s[0, 0, 0, 8], torch.tensor([.6, .5, -.4]))

    def test_bad_anchors_and_padding_zero_masks(self):
        b = example()
        b["hand_xyz"][0, 0, 0, 9] = b["hand_xyz"][0, 0, 0, 0]
        b["hand_mask"][0, 0, 1, 9] = False
        b["hand_xyz"][0, 0, 1, 9] = torch.nan
        b["hand_mask"][0, 1, 1] = False
        b["hand_xyz"][0, 1, 1] = torch.nan
        b["pose_mask"][0, 1, 12] = False
        b["pose_xyz"][0, 1, 12] = torch.nan
        b["time_mask"][0, 2] = False
        pixels = self.rep("e2_shape_image_pos", b)
        body = self.rep("e3_shape_body_pos", b)
        for f in (pixels, body):
            self.assertTrue(torch.isfinite(f).all())
            self.assertFalse(f[0, 0].any())
            self.assertFalse(f[0, 2].any())
            self.assertEqual(f[0, 1, 147:168].sum().item(), 0.0)
        self.assertEqual(pixels[0, 1, -2:].tolist(), [1.0, 0.0])
        self.assertEqual(body[0, 1, -2:].tolist(), [0.0, 0.0])
        b["pose_mask"].zero_()
        self.assertFalse(self.rep("e3_shape_body_pos", b)[..., 168:].any())

    def test_median_excludes_degenerate_frames_and_preserves_partial_hand_box(self):
        b = example()
        # Widths 0.4, 0.2 and 0: median 0.3 over the first two frames.
        b["pose_xyz"][0, 1, 11, 0] = 0.3
        b["pose_xyz"][0, 1, 12, 0] = 0.5
        b["pose_xyz"][0, 2, 12, :2] = b["pose_xyz"][0, 2, 11, :2]
        b["hand_mask"][0, 0, 0, 8] = False
        b["hand_xyz"][0, 0, 0, 8] = torch.tensor([0.99, 0.99, 0.])
        _, valid = hand_shape(b, 1e-4)
        centers, m = image_centers(b, valid)
        position, present = body_centers(b, centers, m, 1e-4)
        torch.testing.assert_close(centers[0, 0, 0], torch.tensor([0.325, 0.4]))
        torch.testing.assert_close(position[0, 0, 0], torch.tensor([-.25, 1/3]))
        self.assertFalse(present[0, 2].any())

    def test_grid_ids_edges_and_missing(self):
        xy = torch.tensor([[-2, -2.5], [-1, -1.25], [1.9, 2.4], [8, -9], [-8, 9], [2, 2.5], [0, 0]])
        mask = torch.tensor([1, 1, 1, 1, 1, 1, 0], dtype=torch.bool)
        grid = position_grid(xy, mask, 4, (-2, 2), (-2.5, 2.5))
        self.assertEqual(grid[:-1].argmax(-1).tolist(), [0, 5, 15, 3, 12, 15])
        torch.testing.assert_close(grid.sum(-1), mask.float())

    def test_complete_non_test_v1_batches(self):
        frozen = read_frozen_backbone()
        torch.set_num_threads(frozen["training"]["num_threads"])
        data = ProtocolData(frozen)
        plan = read_config(POSITION_CONFIG)
        summary = audit(data, plan, 32)
        self.assertTrue(summary["passed"])
        n = 0
        for split in ("train", "val"):
            samples, _ = data.samples(None, split)
            n += len(samples)
            for batch in batches(samples, 32):
                for ident, size in (("e1", 168), ("e2", 174), ("e3", 174), ("e4_g4", 202), ("e4_g8", 298)):
                    config = dict(plan["representations"][ident])
                    if ident.startswith("e4"):
                        config.update({k: plan["grid"][k] for k in ("x_range", "y_range")})
                    features = representation_for(config).transform(batch)
                    self.assertEqual(tuple(features.shape), (*batch["time_mask"].shape, size))
                    self.assertTrue(torch.isfinite(features).all())
                    self.assertFalse(features[~batch["time_mask"]].any())
                    if ident == "e2":
                        self.assertTrue(((features[..., 168:172] >= 0) & (features[..., 168:172] <= 1)).all())
                    if ident.startswith("e4"):
                        enc = features[..., 168:-2].reshape(*features.shape[:2], 2, -1)
                        torch.testing.assert_close(enc.sum(-1), features[..., -2:], rtol=0, atol=0)
        self.assertEqual(n, 376)

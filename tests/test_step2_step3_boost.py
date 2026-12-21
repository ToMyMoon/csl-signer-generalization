"""Unit tests for Step 2 TemporalAttentionPooling and Step 3 motion/interpolation features."""
import unittest

import torch

from src.features.motion_and_interpolation import (
    build_non_region_motion_features,
    interpolate_short_gaps,
)
from src.models.sequence_gru import SequenceGRU
from src.models.temporal_attention_gru import AttentionSequenceGRU


def make_batch():
    torch.manual_seed(42)
    time_mask = torch.tensor([
        [True, True, True, True, True, True, True],
        [True, True, True, True, True, False, False],
    ])
    hand_xyz = torch.rand(2, 7, 2, 21, 3) * 0.3 + 0.35
    hand_mask = torch.ones(2, 7, 2, 21, dtype=torch.bool)
    pose_xyz = torch.rand(2, 7, 33, 3) * 0.2 + 0.4
    pose_xyz[..., 11, :2] = torch.tensor([0.65, 0.45])
    pose_xyz[..., 12, :2] = torch.tensor([0.35, 0.45])
    pose_mask = torch.ones(2, 7, 33, dtype=torch.bool)
    face_xy = torch.rand(2, 7, 10, 2) * 0.1 + 0.45
    face_mask = torch.ones(2, 7, 10, 2)[..., 0] > -1
    return dict(
        hand_xyz=hand_xyz,
        hand_mask=hand_mask,
        pose_xyz=pose_xyz,
        pose_mask=pose_mask,
        face_xy=face_xy,
        face_mask=face_mask,
        time_mask=time_mask,
        target=torch.tensor([3, 7]),
    )


class TestStep2Step3(unittest.TestCase):
    def test_zero_init_attention_matches_mean_pooling(self):
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(11)
        std_gru = SequenceGRU(32, 15, 24, 2, False, 0.0, "mean_over_real_frames")
        attn_gru = AttentionSequenceGRU(
            32, 15, hidden_size=24, num_layers=2, bidirectional=False, dropout=0.0, pooling="attention"
        )
        attn_gru.gru.load_state_dict(std_gru.gru.state_dict())
        attn_gru.classifier.load_state_dict(std_gru.classifier.state_dict())

        x = torch.randn(3, 6, 32)
        mask = torch.tensor([
            [True, True, True, True, True, True],
            [True, True, True, False, False, False],
            [True, True, True, True, False, False],
        ])
        out_std = std_gru(x, mask)
        out_attn, alpha = attn_gru.forward_with_attention(x, mask)
        torch.testing.assert_close(out_attn, out_std, rtol=1e-5, atol=1e-6)
        self.assertTrue(torch.allclose(alpha.sum(dim=1), torch.ones(3)))
        self.assertEqual(float(alpha[1, 3:].sum()), 0.0)

        # Verify gradients flow through attention projection and score layers
        loss = torch.nn.functional.cross_entropy(out_attn, torch.tensor([1, 2, 3]))
        loss.backward()
        self.assertIsNotNone(attn_gru.attn.score.weight.grad)
        self.assertGreater(float(attn_gru.attn.score.weight.grad.abs().sum()), 0.0)

    def test_short_gap_interpolation_exact_and_no_extrapolation(self):
        time_mask = torch.tensor([[True, True, True, True, True, True, False]])
        coords = torch.tensor([0.0, 10.0, 99.0, 99.0, 40.0, 99.0, 99.0]).view(1, 7, 1)
        # Missing at t=0 (boundary -> must NOT extrapolate), t=2,3 (2-frame interior gap -> 20, 30),
        # t=5 (end of real frames -> must NOT extrapolate)
        mask = torch.tensor([[False, True, False, False, True, False, False]])
        out, out_m, was_i = interpolate_short_gaps(coords, mask, time_mask, max_gap=3)
        self.assertFalse(bool(out_m[0, 0]))
        self.assertFalse(bool(out_m[0, 5]))
        self.assertFalse(bool(out_m[0, 6]))
        self.assertTrue(bool(out_m[0, 2]) and bool(out_m[0, 3]))
        self.assertTrue(bool(was_i[0, 2]) and bool(was_i[0, 3]))
        self.assertFalse(bool(was_i[0, 1]) or bool(was_i[0, 4]))
        self.assertAlmostEqual(float(out[0, 2, 0]), 20.0, places=5)
        self.assertAlmostEqual(float(out[0, 3, 0]), 30.0, places=5)

    def test_enriched_motion_features_shape_and_translation_invariance(self):
        b1 = make_batch()
        b1["hand_mask"][0, 2:4, 0] = False  # 2-frame gap on left hand
        f1, _ = build_non_region_motion_features(b1, use_interpolation=True, max_gap=3)
        self.assertEqual(tuple(f1.shape), (2, 7, 328))
        self.assertTrue(torch.isfinite(f1).all())
        # Padded frames must be strictly zero
        self.assertEqual(float(f1[1, 5:].abs().sum()), 0.0)

        # Shift entire person (both hands and pose) by constant (0.12, -0.08) -> features must be invariant!
        b2 = {k: v.clone() for k, v in b1.items()}
        shift = torch.tensor([0.12, -0.08])
        b2["hand_xyz"][..., :2] += shift
        b2["pose_xyz"][..., :2] += shift
        f2, _ = build_non_region_motion_features(b2, use_interpolation=True, max_gap=3)
        torch.testing.assert_close(f1, f2, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()

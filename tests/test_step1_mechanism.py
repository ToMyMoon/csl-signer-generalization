"""Unit tests for Step 1 mechanism and symmetry control models."""
import unittest

import torch

from src.features.learnable_regions import LearnableRegionEncoder
from src.features.gruber_regions import RegionSequenceModel
from src.models.sequence_gru import SequenceGRU
from src.models.step1_mechanism import (
    STEP1_CONDITIONS,
    bilateral_neutral_vector,
    configure_step1_model,
    forward_step1,
    gru_window_pool_forward,
)


def make_synthetic_batch(batch_size=3, seq_len=6):
    torch.manual_seed(7)
    time_mask = torch.tensor([
        [True, True, True, True, True, True],
        [True, True, True, True, False, False],
        [True, True, True, True, True, False],
    ])[:batch_size, :seq_len]
    keep = torch.tensor([
        [False, True, True, True, False, False],
        [False, True, True, False, False, False],
        [True, True, True, True, True, False],
    ])[:batch_size, :seq_len]
    hand_xyz = torch.rand(batch_size, seq_len, 2, 21, 3) * 0.4 + 0.3
    hand_mask = torch.ones(batch_size, seq_len, 2, 21, dtype=torch.bool)
    pose_xyz = torch.rand(batch_size, seq_len, 33, 3) * 0.3 + 0.35
    # Ensure distinct shoulders 11 and 12
    pose_xyz[..., 11, :2] = torch.tensor([0.65, 0.45])
    pose_xyz[..., 12, :2] = torch.tensor([0.35, 0.45])
    pose_mask = torch.ones(batch_size, seq_len, 33, dtype=torch.bool)
    face_xy = torch.rand(batch_size, seq_len, 10, 2) * 0.1 + 0.45
    face_mask = torch.ones(batch_size, seq_len, 10, dtype=torch.bool)
    shape = torch.randn(batch_size, seq_len, 168)
    fixed = torch.rand(batch_size, seq_len, 30)
    return dict(
        hand_xyz=hand_xyz,
        hand_mask=hand_mask,
        pose_xyz=pose_xyz,
        pose_mask=pose_mask,
        face_xy=face_xy,
        face_mask=face_mask,
        time_mask=time_mask,
        keep=keep,
        shape=shape,
        fixed=fixed,
        target=torch.tensor([0, 1, 2])[:batch_size],
    )


def make_model(lambda_sym=0.0):
    enc = LearnableRegionEncoder(
        softness=0.1,
        epsilon=1e-8,
        palm_epsilon=1e-4,
        offset_limit_h=0.75,
        axis_scale_limit=2.0,
        lambda_prior=0.01,
        lambda_sym=lambda_sym,
    )
    gru = SequenceGRU(198, 10, 16, 2, False, 0.0, "mean_over_real_frames")
    return RegionSequenceModel(enc, gru)


class TestStep1Mechanism(unittest.TestCase):
    def test_bilateral_neutral_vector(self):
        v = bilateral_neutral_vector(torch.zeros(2, 3))
        self.assertEqual(tuple(v.shape), (1, 1, 30))
        self.assertEqual(float(v.sum()), 2.0)
        self.assertEqual(float(v[0, 0, 0]), 1.0)
        self.assertEqual(float(v[0, 0, 15]), 1.0)

    def test_window_pool_matches_standard_when_full_window(self):
        b = make_synthetic_batch()
        gru = SequenceGRU(198, 10, 16, 2, False, 0.0, "mean_over_real_frames")
        gru.eval()
        feats = torch.cat((b["shape"], b["fixed"]), dim=-1)
        out_std = gru(feats, b["time_mask"])
        out_win = gru_window_pool_forward(gru, feats, b["time_mask"], b["time_mask"])
        torch.testing.assert_close(out_std, out_win, rtol=1e-6, atol=1e-6)

    def test_all_conditions_forward_and_backward_finite(self):
        b = make_synthetic_batch()
        cfg = {
            "training": {"seed": 0},
            "model": {
                "name": "sequence_gru",
                "hidden_size": 16,
                "num_layers": 2,
                "bidirectional": False,
                "dropout": 0.0,
                "pooling": "mean_over_real_frames",
            },
        }
        for cond in STEP1_CONDITIONS:
            m = make_model(lambda_sym=0.1 if "e8" in cond else 0.0)
            m = configure_step1_model(m, cfg, 10, cond)
            logits = forward_step1(m, b, cond)
            self.assertEqual(tuple(logits.shape), (3, 10))
            self.assertTrue(torch.isfinite(logits).all())
            loss = torch.nn.functional.cross_entropy(logits, b["target"])
            loss.backward()
            for p in m.backbone.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            if cond == "e8_sym001_height":
                self.assertAlmostEqual(m.encoder.lambda_sym, 0.01)


if __name__ == "__main__":
    unittest.main()

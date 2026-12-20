"""Verify exact forward, gradient, and speed equivalence of FastRegionCache."""
import time
import unittest
from pathlib import Path

import torch

from src.features.fast_region_cache import FastRegionCache
from src.features.learnable_regions import LearnableRegionEncoder


def make_synthetic_batch(batch_size=3, seq_len=6):
    torch.manual_seed(7)
    time_mask = torch.tensor([
        [True, True, True, True, True, True],
        [True, True, True, True, False, False],
        [True, True, True, True, True, False],
    ])[:batch_size, :seq_len]
    hand_xyz = torch.rand(batch_size, seq_len, 2, 21, 3) * 0.4 + 0.3
    hand_mask = torch.ones(batch_size, seq_len, 2, 21, dtype=torch.bool)
    pose_xyz = torch.rand(batch_size, seq_len, 33, 3) * 0.3 + 0.35
    pose_xyz[..., 11, :2] = torch.tensor([0.65, 0.45])
    pose_xyz[..., 12, :2] = torch.tensor([0.35, 0.45])
    pose_mask = torch.ones(batch_size, seq_len, 33, dtype=torch.bool)
    face_xy = torch.rand(batch_size, seq_len, 10, 2) * 0.1 + 0.45
    face_mask = torch.ones(batch_size, seq_len, 10, dtype=torch.bool)
    return dict(
        hand_xyz=hand_xyz, hand_mask=hand_mask, pose_xyz=pose_xyz, pose_mask=pose_mask,
        face_xy=face_xy, face_mask=face_mask, time_mask=time_mask,
    )


class TestFastRegionCache(unittest.TestCase):
    def test_exact_forward_and_gradient_equivalence_synthetic(self):
        b = make_synthetic_batch(batch_size=3, seq_len=6)
        # Include missing hands and missing face frames to exercise all mask branches
        b["hand_mask"][0, 2] = False
        b["face_mask"][1, 1, 2] = False

        torch.manual_seed(123)
        enc1 = LearnableRegionEncoder(
            softness=0.1, epsilon=1e-8, palm_epsilon=1e-4,
            offset_limit_h=0.75, axis_scale_limit=2.0, lambda_prior=0.01, lambda_sym=0.1,
        )
        with torch.no_grad():
            for p in enc1.parameters():
                p.normal_(0.0, 0.4)

        enc2 = LearnableRegionEncoder(
            softness=0.1, epsilon=1e-8, palm_epsilon=1e-4,
            offset_limit_h=0.75, axis_scale_limit=2.0, lambda_prior=0.01, lambda_sym=0.1,
        )
        enc2.load_state_dict(enc1.state_dict())

        cache = FastRegionCache(b, enc2)
        ids = torch.tensor([0, 1, 2])
        out_orig = enc1.region_vectors(b)
        out_fast = cache.region_vectors(enc2, ids, 6)
        torch.testing.assert_close(out_fast, out_orig, rtol=1e-5, atol=1e-6)

        grad_w = torch.randn_like(out_orig)
        (out_orig * grad_w).sum().backward()
        (out_fast * grad_w).sum().backward()
        for (n1, p1), (n2, p2) in zip(enc1.named_parameters(), enc2.named_parameters()):
            self.assertEqual(n1, n2)
            torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-5, atol=1e-6)

    def test_real_v2_data_equivalence_if_available(self):
        root = Path(__file__).resolve().parents[1] / "outputs/temporal_regions_study_v2"
        if not (root / "inputs.pt").exists():
            self.skipTest("No local inputs.pt")
        from scripts.temporal_inputs import Study
        study = Study(root)
        model, _, _ = study.model("e8", 0, 1)
        ckpt = torch.load(root / "e8_height_s0_f1/epoch50.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])

        t0 = time.perf_counter()
        cache = FastRegionCache(study.raw, model.encoder)
        build_sec = time.perf_counter() - t0

        ids = study.split(1, "val")[:64]
        b = study.batch(ids, "height")
        end = b["time_mask"].shape[1]

        t1 = time.perf_counter()
        orig = model.encoder.region_vectors(b)
        orig_sec = time.perf_counter() - t1

        t2 = time.perf_counter()
        fast = cache.region_vectors(model.encoder, ids, end)
        fast_sec = time.perf_counter() - t2

        torch.testing.assert_close(fast, orig, rtol=1e-5, atol=1e-6)
        print(f"\n[FastRegionCache] build={build_sec:.2f}s | orig_64={orig_sec*1000:.1f}ms vs fast_64={fast_sec*1000:.1f}ms")


if __name__ == "__main__":
    unittest.main()

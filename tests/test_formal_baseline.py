import unittest

import numpy as np
import torch
from torch import nn

from src.features.landmark_augmentation import augment_sequence
from src.features.representations import representation_for
from src.models.masked_gru import MaskedHandGRU
from src.models.sequence_gru import SequenceGRU
from src.training.baseline import check_evaluation_access


class FormalBaselineTests(unittest.TestCase):
    def test_test_access_requires_both_explicit_conditions(self):
        for stage, flag in ((None, False), ("M2", False), ("M2", True), ("M6", False)):
            with self.subTest(stage=stage, flag=flag), self.assertRaisesRegex(ValueError, "M6"):
                check_evaluation_access(stage, "test", flag)
        check_evaluation_access("M6", "test", True)
        check_evaluation_access("M2", "val")
        with self.assertRaisesRegex(ValueError, "CV"):
            check_evaluation_access("M6", "test", True, fold=1)

    def test_e0_reproduces_the_legacy_network_with_shared_weights(self):
        torch.manual_seed(0)
        batch = dict(hand_xyz=torch.randn(3, 6, 2, 21, 3),
                     hand_mask=torch.rand(3, 6, 2, 21) > 0.3,
                     time_mask=torch.arange(6)[None, :] < torch.tensor([6, 1, 4])[:, None])
        batch["hand_xyz"][~batch["hand_mask"]] = float("nan")
        rep = representation_for({"name": "e0_hand_image_xyz"})
        legacy = MaskedHandGRU(6, 12).eval()
        formal = SequenceGRU(rep.size, 6, 12, 1, False, 0, "mean_over_real_frames").eval()
        formal.load_state_dict(legacy.state_dict())
        torch.testing.assert_close(formal(rep.transform(batch), batch["time_mask"]), legacy(**batch), atol=0, rtol=0)

    def test_spatial_and_temporal_augmentation_keep_synchronized_masks(self):
        n = 9
        points = np.broadcast_to(np.arange(n, dtype=np.float32)[:, None, None, None]/10, (n, 2, 21, 3)).copy()
        hands = np.ones((n, 2, 21), dtype=bool)
        hands[:, 1] = False
        pose = np.ones((n, 33), dtype=bool)
        pose[:, 1:] = False
        sample = dict(hand_xyz=points, pose_xyz=np.pad(points[:, 0], ((0, 0), (0, 12), (0, 0))),
                      hand_mask=hands, pose_mask=pose, time_mask=np.ones(n, dtype=bool),
                      hand_valid=hands.any(-1), source_indices=np.arange(n), source_rows=np.arange(n),
                      side_to_detection=np.zeros((n, 2), dtype=np.int64))
        config = dict(enabled=True, speed_jitter=.15, frame_drop_probability=.1, scale_jitter=.05,
                      translation=.025, rotation_degrees=5.)
        originals = {name: sample[name].copy() for name in ("hand_xyz", "pose_xyz", "hand_mask", "pose_mask")}
        augmented = augment_sequence(sample, config, np.random.default_rng(0))
        rows = augmented["source_rows"]
        self.assertGreater(len(rows), 0)
        np.testing.assert_array_equal(augmented["hand_mask"], hands[rows])
        np.testing.assert_array_equal(augmented["pose_mask"], pose[rows])
        np.testing.assert_array_equal(augmented["hand_xyz"][:, 0, 0], augmented["pose_xyz"][:, 0])
        self.assertTrue((augmented["hand_xyz"][~augmented["hand_mask"]] == 0).all())
        self.assertTrue((augmented["pose_xyz"][~augmented["pose_mask"]] == 0).all())
        for name, original in originals.items():
            np.testing.assert_array_equal(sample[name], original)

    def test_bidirectional_multilayer_path_learns_a_tiny_fixed_batch(self):
        torch.manual_seed(0)
        model = SequenceGRU(4, 3, 8, 2, True, .3, "mean_over_real_frames")
        opt = torch.optim.AdamW(model.parameters(), lr=.03)
        t = torch.arange(5)[None, :] < torch.tensor([3, 4, 5, 2, 3, 4])[:, None]
        y = torch.arange(6) % 3
        x = nn.functional.one_hot(y, 4).float()[:, None, :].expand(-1, 5, -1)
        model.eval()
        start = nn.functional.cross_entropy(model(x, t), y).item()
        model.train()
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(model(x, t), y).backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            opt.step()
        model.eval()
        self.assertLess(nn.functional.cross_entropy(model(x, t), y).item(), start * .7)

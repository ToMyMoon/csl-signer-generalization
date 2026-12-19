import unittest

import numpy as np

from scripts.protocol_landmark_quality import assign_and_summarize, match_reference, verify_exact


class ProtocolLandmarkQualityTests(unittest.TestCase):
    def test_reference_alignment_precedes_exact_comparison(self):
        def record(member, row):
            return dict(member=member, row=row, sha256=member, file_id=1, frame_index=0)
        old = [record("a", 0), record("b", 1)]
        rows = match_reference([record("b", 0), record("a", 1)], old)
        reference = {"value": np.array([np.nan, 3], np.float32)}
        current = {"value": np.array([3, np.nan], np.float32)}
        verify_exact(current, reference, rows)
        current["value"][0] = np.nextafter(np.float32(3), np.float32(4))
        with self.assertRaises(ValueError):
            verify_exact(current, reference, rows)
        with self.assertRaises(ValueError):
            match_reference([dict(record("a", 0), sha256="different"), record("b", 1)], old)

    def test_missing_streak_is_bounded_by_sequence_and_report_is_by_role(self):
        records = [{"sequence": f"{signer}/front/{word}"} for signer, word in
                   [("A","0001"), ("B","0001"), ("B","0001"), ("B","0002"), ("C","0001")]]
        n = len(records)
        raw = {}
        for prefix, slots, points in (("hand", 2, 21), ("pose", 1, 33)):
            raw[f"{prefix}_xyz"] = np.full((n, slots, points, 3), np.nan, np.float32)
            raw[f"{prefix}_usable"] = np.zeros((n, slots, points), bool)
            raw[f"{prefix}_detected"] = np.zeros((n, slots), bool)
        config = dict(max_wrist_distance=.75, assignment_margin=.15)
        out, stats = assign_and_summarize(records, raw, config, {"train":["A"], "test":["B","C"]})
        self.assertTrue(np.isnan(out["xyz"]).all())
        self.assertTrue((out["side_to_detection"] == -1).all())
        self.assertFalse(out["usable"].any())
        self.assertEqual(set(stats), {"train","test"})
        self.assertEqual(stats["test"]["sequences"], 3)
        self.assertEqual(stats["test"]["longest_no_assigned_hand"], 2)
        self.assertEqual(stats["test"]["statuses"], {"no_shoulders":4})

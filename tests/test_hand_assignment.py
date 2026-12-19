import unittest
import numpy as np
from src.features.hand_assignment import assign_hands, longest_missing, validate_sequence


class AssignmentTests(unittest.TestCase):
    def setUp(self):
        self.pose = np.zeros((33, 2))
        self.pose[11], self.pose[12] = [100, 100], [200, 100]
        self.pose[15], self.pose[16] = [90, 150], [210, 150]
        self.valid = np.ones(33, dtype=bool)

    def test_order_swap_and_crossed_arms(self):
        hands = np.array([[210, 150], [90, 150]])
        ids, _, status = assign_hands(hands, [True, True], self.pose, self.valid)
        np.testing.assert_array_equal(ids, [1, 0])
        self.pose[[15, 16]] = self.pose[[16, 15]]
        ids, _, _ = assign_hands(hands, [True, True], self.pose, self.valid)
        np.testing.assert_array_equal(ids, [0, 1])

    def test_ambiguous_single_hand_not_guessed(self):
        ids, _, status = assign_hands(np.array([[150, 150]]), [True], self.pose, self.valid)
        self.assertEqual(status, "ambiguous")
        np.testing.assert_array_equal(ids, [-1, -1])

    def test_missing_and_far_points(self):
        ids, _, _ = assign_hands(np.array([[90, 150], [900, 900]]), [True, True], self.pose, self.valid)
        np.testing.assert_array_equal(ids, [0, -1])
        self.valid[11] = False
        ids, _, status = assign_hands(np.array([[90, 150]]), [True], self.pose, self.valid)
        self.assertEqual(status, "no_shoulders")
        self.assertTrue((ids == -1).all())

    def test_scale_invariance(self):
        h = np.array([[90, 150], [210, 150]])
        ids, d, _ = assign_hands(h, [True, True], self.pose, self.valid)
        ids2, d2, _ = assign_hands(h * 2 + 10, [True, True], self.pose * 2 + 10, self.valid)
        np.testing.assert_array_equal(ids, ids2)
        np.testing.assert_allclose(d, d2)

    def test_sequence_validation_and_gaps(self):
        rows = [dict(sequence="s", sequence_frames=3, frame_index=i) for i in range(3)]
        validate_sequence(rows)
        for wrong in (rows[:2], rows[::-1], [rows[0], rows[0], rows[2]]):
            with self.assertRaises(ValueError):
                validate_sequence(wrong)
        self.assertEqual(longest_missing([False, False, True, False]), 2)


if __name__ == "__main__":
    unittest.main()

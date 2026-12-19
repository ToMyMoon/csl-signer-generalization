import unittest
from types import SimpleNamespace as Point
import numpy as np
from src.features.landmark_quality import pack_landmarks
from src.features.sequence_quality import validate_pool, validate_arrays, coverage


class SequenceQualityTests(unittest.TestCase):
    def arrays(self):
        arrays = {}
        for prefix, slots, points in (("hand",2,21),("pose",1,33)):
            groups = [[Point(x=.5,y=.5,z=0,visibility=1,presence=1) for _ in range(points)]]
            rows = [pack_landmarks([],slots,points),pack_landmarks(groups,slots,points)]
            arrays.update({f"{prefix}_{key}":np.stack([r[key] for r in rows]) for key in rows[0]})
        return arrays

    def test_missing_arrays_and_output_counts(self):
        a = self.arrays()
        validate_arrays(a,2)
        stats = coverage([0,1],[],a,np.array([[-1,-1],[0,-1]]))
        self.assertEqual((stats['raw_zero'],stats['raw_one'],stats['assigned_zero']), (1,1,1))
        self.assertEqual(stats['fully_in_frame_detected_hands'],1)

    def test_usable_outside_point_is_rejected(self):
        a = self.arrays()
        a['hand_xyz'][1,0,0,0] = 2
        with self.assertRaisesRegex(ValueError,'bounds'):
            validate_arrays(a,2)

    def test_missing_zero_filled_coordinates_are_rejected(self):
        a = self.arrays()
        a['hand_xyz'][0] = 0
        a['hand_finite'][0] = True
        a['hand_in_frame'][0] = True
        with self.assertRaisesRegex(ValueError,'NaN'):
            validate_arrays(a,2)

    def test_pool_is_complete_and_front_only(self):
        rows=[dict(sequence='P/front/0001',frame_index=i,sequence_frames=2) for i in range(2)]
        config=dict(view='front',expected_frames=2,expected_sequences=1,expected_classes=1,expected_signers=['P'])
        validate_pool(rows,config)
        for invalid in (rows[:1],[dict(r,sequence='P/left/0001') for r in rows]):
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):
                validate_pool(invalid,config)


if __name__=='__main__':
    unittest.main()

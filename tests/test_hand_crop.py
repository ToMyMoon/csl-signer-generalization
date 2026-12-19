import unittest
from types import SimpleNamespace as Point
import numpy as np
from src.features.hand_crop import wrist_crop_box, restore_landmarks
from src.features.landmark_quality import pack_landmarks


class CropTests(unittest.TestCase):
    def test_coordinate_mapping_and_outside_mask(self):
        groups = [[Point(x=0, y=0, z=.2), Point(x=1, y=1, z=-.2)]]
        restored = restore_landmarks(groups, (-20, 10, 80, 110), (200, 100))
        packed = pack_landmarks(restored, 1, 2)
        np.testing.assert_allclose(packed['xyz'][0], [[-.1,.1,.1],[.4,1.1,-.1]])
        self.assertFalse(packed['usable'].any())

    def test_identity_and_missing(self):
        p = Point(x=.2, y=.3, z=-.1)
        mapped = restore_landmarks([[p]], (0,0,200,100), (200,100))[0][0]
        np.testing.assert_allclose([mapped.x,mapped.y,mapped.z],[p.x,p.y,p.z])
        self.assertEqual(restore_landmarks([], (0,0,200,100), (200,100)), [])

    def test_crop_covers_wrists_and_fallbacks(self):
        pose = dict(xyz=np.zeros((1,33,3)), usable=np.zeros((1,33),bool))
        self.assertEqual(wrist_crop_box(pose,(200,200),.5,32)[1], 'fallback_no_shoulders')
        pose['usable'][0,[11,12,15,16]]=True
        pose['xyz'][0,[11,12,15,16],:2]=[[.3,.3],[.7,.3],[.1,.5],[.4,.5]]
        box,status=wrist_crop_box(pose,(200,200),.5,32)
        self.assertEqual(status,'wrist_roi')
        self.assertEqual(box[2]-box[0],box[3]-box[1])
        self.assertLessEqual(box[0],20)
        self.assertGreaterEqual(box[2],80)
        pose['usable'][0,[15,16]]=False
        self.assertEqual(wrist_crop_box(pose,(200,200),.5,32)[1], 'fallback_no_wrists')

    def test_reject_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            restore_landmarks([], (0,0,0,10), (200,100))


if __name__ == '__main__':
    unittest.main()

import unittest
import numpy as np
from src.datasets.landmark_sequences import LandmarkSequenceDataset, temporal_indices, collate_sequences


def fixture():
    records = [dict(row=i,sequence='P/front/0007',sequence_frames=3,frame_index=i) for i in range(3)]
    hand = np.full((3,2,21,3),np.nan,np.float32)
    mask = np.zeros((3,2,21),bool)
    sides = np.full((3,2),-1,np.int64)
    hand[0,0]=0; mask[0,0]=True; sides[0,0]=0
    hand[2,1]=.5; mask[2,1]=True; sides[2,1]=1
    pose = np.full((3,33,3),.5,np.float32)
    return records,hand,mask,pose,np.ones((3,33),bool),sides


class SequenceInputTests(unittest.TestCase):
    def test_uniform_endpoints_and_old_five_frame_rule(self):
        np.testing.assert_array_equal(temporal_indices(10,5),[0,2,4,7,9])
        for length in range(1,60):
            for target in (5,8,16,32):
                ids=temporal_indices(length,target);real=ids[ids>=0]
                self.assertEqual(len(set(real)),min(length,target))
                self.assertTrue((np.diff(real)>0).all())
                if len(real)>1:self.assertEqual((real[0],real[-1]),(0,length-1))

    def test_short_sequences_pad_without_repeating(self):
        np.testing.assert_array_equal(temporal_indices(3,5),[0,1,2,-1,-1])
        np.testing.assert_array_equal(temporal_indices(1,3),[0,-1,-1])
        np.testing.assert_array_equal(temporal_indices(6,1),[2])

    def test_invalid_sampling_parameters(self):
        for value in (0,-1,2.5,True):
            with self.subTest(value=value),self.assertRaises(ValueError):temporal_indices(5,value)
        with self.assertRaises(ValueError):temporal_indices(0)

    def test_real_zero_missing_hand_and_time_padding_are_distinct(self):
        data=LandmarkSequenceDataset(*fixture(),sample_count=5)
        sample=data[0]
        self.assertTrue(sample['hand_mask'][0,0].all())
        self.assertEqual(sample['hand_xyz'][0,0].sum(),0)
        self.assertTrue(sample['time_mask'][1])
        self.assertFalse(sample['hand_valid'][1].any())
        self.assertFalse(sample['time_mask'][3:].any())
        self.assertTrue(np.isfinite(sample['hand_xyz']).all())
        self.assertEqual(sample['class_id'],'0007')
        self.assertEqual(sample['hand_xyz'].dtype,np.float32)

    def test_fetching_and_mutating_a_sample_never_changes_sources(self):
        source=fixture();data=LandmarkSequenceDataset(*source)
        sample=data[0];sample['hand_xyz'][:]=99;sample['pose_mask'][:]=False
        self.assertTrue(np.isnan(source[1][1]).all())
        self.assertLessEqual(data[0]['hand_xyz'].max(),1)
        self.assertTrue(data[0]['pose_mask'].all())

    def test_batch_padding_preserves_masks_and_provenance(self):
        source=fixture()
        full=LandmarkSequenceDataset(*source)[0]
        short=LandmarkSequenceDataset(*source,sample_count=1)[0]
        batch=collate_sequences([full,short])
        self.assertEqual(batch['hand_xyz'].shape,(2,3,2,21,3))
        np.testing.assert_array_equal(batch['source_indices'][1],[1,-1,-1])
        np.testing.assert_array_equal(batch['time_mask'][1],[True,False,False])
        self.assertFalse(batch['pose_mask'][1,1:].any())
        self.assertEqual(batch['target'].dtype,np.int64)

    def test_partial_or_wrong_view_sequence_is_rejected(self):
        for mutation in ('view','frame','row'):
            args=list(fixture());records=[dict(r) for r in args[0]]
            if mutation=='view':records[0]['sequence']='P/left/0007'
            if mutation=='frame':records[1]['frame_index']=2
            if mutation=='row':records[1]['row']=0
            args[0]=records
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):LandmarkSequenceDataset(*args)

    def test_invalid_masked_coordinate_is_rejected(self):
        args=list(fixture());args[1][0,0,0,0]=2
        with self.assertRaisesRegex(ValueError,'inside'):LandmarkSequenceDataset(*args)

    def test_unassigned_hands_cannot_be_zero_filled_in_source(self):
        args=list(fixture());args[1][1]=0
        with self.assertRaisesRegex(ValueError,'NaN'):LandmarkSequenceDataset(*args)

    def test_empty_batch_is_rejected(self):
        with self.assertRaises(ValueError):collate_sequences([])


if __name__=='__main__':unittest.main()

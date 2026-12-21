import unittest

import numpy as np
import torch
from scripts.route2_probe_tools import splits,probe,anchor_offsets,apply_offsets,rank_gain,pool
from scripts.probe_development_signers import linear_probe
from scripts.check_route2_torso import calibrate_scale, adjust, torso
from scripts.check_route2_identity_masks import common_words


class TestRoute2Identity(unittest.TestCase):
    def test_pair_and_null(self):
        ids=[f"{p}/front/{i:04d}" for p in ("a","b") for i in range(200)]
        people,y,null,groups=splits(ids,1,dict(permutations=9,extra_word_seeds=[21]),
                  dict(negative_control_seed=1,word_folds=5,word_seed=42))
        for g in groups:
            self.assertTrue(np.array_equal(g[:200],g[200:]))
            self.assertTrue(np.array_equal(null[:200],-null[200:]))
            for x,expected in ((y[:,None],1.),(np.ones((400,1)),.5)):
                for result in probe(x,y,null,g,.1,.01).values():
                    self.assertEqual(result[:,0].mean(),expected)
            x=np.random.default_rng(17).standard_normal((400,384))
            self.assertEqual(probe(x,y,null,g,.1,.01)["linear"][:,0].mean(),
                             linear_probe(x,y,g,.1)["accuracy"])

    def test_crossfit_geometry(self):
        tr,va=np.arange(4),np.arange(4,8)
        owners=np.array(list("aabbccdd"))
        geom=np.repeat([0.,2.,3.,5.],2)[:,None,None]
        groups=np.array([0,1,0,1])
        dif=anchor_offsets(geom,owners,tr,va,groups)
        np.testing.assert_array_equal(dif.ravel(),[-2,-2,-4,-4])
        geom[4]=10.
        self.assertEqual(anchor_offsets(geom,owners,tr,va,groups)[0,0,0],-2.)
        raw=dict(face_xy=torch.zeros(2,3,10,2),pose_xyz=torch.zeros(2,3,33,3))
        valid=torch.ones(2,3,11,dtype=torch.bool)
        valid[0,0]=False
        out=apply_offsets(raw,torch.ones(2,3),valid,np.ones((2,11,2),dtype=np.float32),1)
        self.assertEqual(out['face_xy'][0,0].sum(),0)
        self.assertEqual(out['pose_xyz'][:,:,1:].sum(),0)
        self.assertEqual(raw['face_xy'].sum(),0)

    def test_cohort_and_bins(self):
        shape=np.zeros((6,5,1))
        pos=np.tile(np.arange(5)[None,:,None],(6,1,1))
        self.assertTrue((rank_gain(shape,pos)>0).all())
        self.assertTrue((rank_gain(pos,pos)==0).all())
        seq=torch.arange(8,dtype=torch.float32).reshape(1,8,1)
        np.testing.assert_array_equal(pool(seq,torch.arange(8)[None,:]<6,3),[[.5,2.5,4.5]])

    def test_pair_matching_and_torso(self):
        keep=common_words(["x","y","y","x"],[True,True,True,False])
        np.testing.assert_array_equal(keep,[False,True,True,False])
        tr,va=np.arange(4),np.arange(4,8)
        scale=calibrate_scale(np.array([1.,1.,3.,3.,4.,2.,1.,1.]),np.array(list("aabbccdd")),
                              tr,va,np.array([0,1,0,1]))
        np.testing.assert_allclose(scale.numpy(),[1.,.5,2.,2.])
        raw=dict(pose_xyz=torch.zeros(1,4,33,3),pose_mask=torch.ones(1,4,33,dtype=torch.bool),
                 face_xy=torch.zeros(1,4,10,2),face_mask=torch.ones(1,4,10,dtype=torch.bool),
                 hand_xyz=torch.zeros(1,4,2,21,3),hand_mask=torch.ones(1,4,2,21,dtype=torch.bool),
                 time_mask=torch.ones(1,4,dtype=torch.bool))
        raw["pose_xyz"][:,:,11,0]=.5
        raw["pose_xyz"][:,:,23:25,1]=.5
        raw["hand_xyz"][...,1]=.25
        raw["hand_xyz"][...,9,0]=.125
        out=adjust(raw,torch.tensor([1.5]))
        np.testing.assert_allclose(torso(out),[1.5])
        torch.testing.assert_close(out["hand_xyz"][...,1],raw["hand_xyz"][...,1]*1.5)
        torch.testing.assert_close(out["hand_xyz"][...,0],raw["hand_xyz"][...,0])

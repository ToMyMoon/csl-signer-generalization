import io
import unittest
import numpy as np
import torch

from src.models.masked_gru import MaskedHandGRU
from src.training.sanity import metrics,verify_signer_roles


class MaskedGRUTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7);torch.set_num_threads(1)
        self.model=MaskedHandGRU(6,8).eval()
        self.xyz=torch.rand(2,4,2,21,3)
        self.mask=torch.ones(2,4,2,21,dtype=torch.bool)
        self.time=torch.tensor([[True,True,True,True],[True,True,False,False]])

    def test_logits_ignore_right_padding_and_its_values(self):
        expected=self.model(self.xyz,self.mask,self.time)
        xyz=torch.cat((self.xyz,torch.full((2,3,2,21,3),float('nan'))),dim=1)
        mask=torch.cat((self.mask,torch.ones(2,3,2,21,dtype=torch.bool)),dim=1)
        time=torch.cat((self.time,torch.zeros(2,3,dtype=torch.bool)),dim=1)
        torch.testing.assert_close(expected,self.model(xyz,mask,time),rtol=0,atol=0)

    def test_masked_coordinates_do_not_affect_logits(self):
        mask=self.mask.clone();mask[:,:,0]=False
        expected=self.model(self.xyz,mask,self.time)
        xyz=self.xyz.clone();xyz[:,:,0]=float('nan')
        torch.testing.assert_close(expected,self.model(xyz,mask,self.time),rtol=0,atol=0)

    def test_all_missing_hands_still_give_finite_outputs_and_gradients(self):
        result=self.model(torch.full_like(self.xyz,float('nan')),torch.zeros_like(self.mask),self.time)
        result.sum().backward()
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.model.parameters()))

    def test_empty_or_holey_time_masks_are_rejected(self):
        for time in (torch.zeros_like(self.time),torch.tensor([[True,False,True,False],[True,True,False,False]])):
            with self.assertRaises(ValueError):self.model(self.xyz,self.mask,time)

    def test_valid_nan_is_rejected(self):
        xyz=self.xyz.clone();xyz[0,0,0,0,0]=float('nan')
        with self.assertRaises(ValueError):self.model(xyz,self.mask,self.time)

    def test_state_roundtrip_preserves_predictions(self):
        buffer=io.BytesIO();torch.save(self.model.state_dict(),buffer);buffer.seek(0)
        clone=MaskedHandGRU(6,8).eval();clone.load_state_dict(torch.load(buffer,weights_only=True))
        torch.testing.assert_close(self.model(self.xyz,self.mask,self.time),clone(self.xyz,self.mask,self.time),rtol=0,atol=0)

    def test_signer_roles_reject_overlap(self):
        with self.assertRaisesRegex(ValueError,'overlap'):
            verify_signer_roles(dict(fit_signers=['A'],validation_signers=['A'],test_signers=[]))
        roles=verify_signer_roles(dict(fit_signers=['A'],validation_signers=[],test_signers=[]))
        self.assertEqual(roles['fit_signers'],['A'])

    def test_metrics_include_class_signer_and_confusion_details(self):
        scores=np.array([[9,0,0,0,0,0],[1,2,0,0,0,0]],dtype=np.float32)
        result=metrics(scores,[0,0],dict(signer_id=['A','B']),['0000','0001','0002','0003','0004','0005'],
                       {f'{i:04d}':str(i) for i in range(6)})
        self.assertEqual(result['top1'],.5)
        self.assertEqual(result['top5'],1)
        self.assertEqual(result['confusion_matrix'][0][:2],[1,1])
        self.assertEqual(result['per_class'][0]['samples'],2)
        self.assertEqual(len(result['per_signer']),2)


if __name__=='__main__':unittest.main()

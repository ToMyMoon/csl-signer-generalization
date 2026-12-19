"""Small recurrent classifier for engineering sanity checks, not a paper reproduction."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class MaskedHandGRU(nn.Module):
    def __init__(self, num_classes, hidden_size=64):
        super().__init__()
        self.gru = nn.GRU(2*21*(3+1), hidden_size, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, hand_xyz, hand_mask, time_mask):
        if hand_xyz.ndim!=5 or hand_xyz.shape[2:]!=(2,21,3):
            raise ValueError('Expected hand coordinates [B,T,2,21,3]')
        if hand_mask.shape!=hand_xyz.shape[:-1] or hand_mask.dtype!=torch.bool:
            raise ValueError('Invalid hand point mask')
        if time_mask.shape!=hand_xyz.shape[:2] or time_mask.dtype!=torch.bool:
            raise ValueError('Invalid temporal mask')
        lengths=time_mask.sum(dim=1)
        prefix=torch.arange(time_mask.shape[1],device=time_mask.device)[None,:]<lengths[:,None]
        if (lengths<1).any() or not torch.equal(prefix,time_mask):
            raise ValueError('Real frames must form a nonempty prefix before right padding')
        valid=hand_mask & time_mask[:,:,None,None]
        # where, rather than multiplication, also suppresses masked NaNs.
        values=torch.where(valid[:,:,:,:,None],hand_xyz,torch.zeros_like(hand_xyz))
        if not torch.isfinite(values).all():
            raise ValueError('A usable coordinate is not finite')
        features=torch.cat((values.flatten(2),valid.to(values.dtype).flatten(2)),dim=-1)
        packed=pack_padded_sequence(features,lengths.cpu(),batch_first=True,enforce_sorted=False)
        output,_=self.gru(packed)
        output,_=pad_packed_sequence(output,batch_first=True)
        real_time=time_mask[:,:output.shape[1]]
        pooled=(output*real_time[:,:,None]).sum(dim=1)/lengths[:,None]
        return self.classifier(pooled)

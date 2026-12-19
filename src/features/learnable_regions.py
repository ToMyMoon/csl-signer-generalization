"""Bounded E6 offsets and scales with optional soft bilateral symmetry."""
import math

import torch
from torch import nn

from src.features.gruber_regions import GruberRegionEncoder, RECTANGLES


PAIRED = ("eyes", "cheeks", "ears", "shoulders")
UNPAIRED = tuple(r for r in RECTANGLES if r not in (*PAIRED, "other_hand"))


class LearnableRegionEncoder(GruberRegionEncoder):
    def __init__(self, *, offset_limit_h, axis_scale_limit, lambda_prior, lambda_sym, **kwargs):
        super().__init__(smooth=True, **kwargs)
        if (offset_limit_h <= 0 or axis_scale_limit <= 1 or lambda_prior < 0 or lambda_sym < 0
                or not all(map(math.isfinite, (offset_limit_h, axis_scale_limit, lambda_prior, lambda_sym)))):
            raise ValueError("Invalid learnable geometry or penalty constants")
        self.offset_limit = float(offset_limit_h)
        self.log_limit = math.log(axis_scale_limit)
        self.lambda_prior, self.lambda_sym = float(lambda_prior), float(lambda_sym)
        self.single_raw = nn.Parameter(torch.zeros(len(UNPAIRED), 4))
        # Instance order is image-left / image-right, matching E6 geometry.
        self.paired_raw = nn.Parameter(torch.zeros(len(PAIRED), 2, 4))
        self.arm_log_raw = nn.Parameter(torch.zeros(()))
        self.other_log_raw = nn.Parameter(torch.zeros(()))

    def bounded(self, raw):
        limits = self.offsets.new_tensor([self.offset_limit,self.offset_limit,self.log_limit,self.log_limit])
        return raw.to(limits.dtype).tanh()*limits

    def learned_ratios(self):
        single,paired = self.bounded(self.single_raw),self.bounded(self.paired_raw)
        zero = single.new_zeros(2)
        other_log = self.log_limit*self.other_log_raw.to(self.offsets.dtype).tanh()
        offsets, half = [], []
        for i,name in enumerate(RECTANGLES):
            if name in PAIRED:
                theta = paired[PAIRED.index(name)]
                # Outward-positive x: image-left uses minus, image-right uses plus.
                delta = theta[:,:2]*theta.new_tensor([[-1,1],[1,1]])
                logscale = theta[:,2:]
            elif name == "other_hand":
                delta = zero.expand(2,2)
                logscale = other_log.expand(2,2)
            else:
                theta = single[UNPAIRED.index(name)]
                delta, logscale = theta[:2].expand(2,2),theta[2:].expand(2,2)
            offsets.append(self.offsets[i]+delta.to(self.offsets.dtype))
            half.append(self.half_extents[i]*logscale.to(self.half_extents.dtype).exp())
        arm = self.arm_radius*(self.log_limit*self.arm_log_raw.to(self.arm_radius.dtype).tanh()).exp()
        return torch.stack(offsets),torch.stack(half),arm

    def regularizers(self):
        """Return weighted terms. The prior acts on the raw zero-centered variables."""
        prior = sum(param.square().sum() for param in self.parameters())*self.lambda_prior
        theta = self.bounded(self.paired_raw)
        symmetry = (theta[:,0]-theta[:,1]).square().sum()*self.lambda_sym
        return prior,symmetry

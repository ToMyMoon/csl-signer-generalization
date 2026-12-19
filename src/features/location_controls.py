"""Post-M6 controls. Work on a batch of complete sequences, never across clips."""
import torch

from src.features.representations import hand_shape


def interpolate_face(batch, gap):
    mask = batch["face_mask"].clone()
    face = batch["face_xy"].clone()
    valid = mask.all(-1) & batch["time_mask"]
    added = torch.zeros_like(valid)
    for width in range(1, min(gap+1, valid.size(1)-1)):
        # Match only bounded runs of originally absent frames.
        holes = valid[:, :-width-1] & valid[:, width+1:]
        for t in range(1, width+1):
            holes &= ~valid[:, t:t+holes.size(1)]
        row, start = torch.where(holes)
        for t in range(1, width+1):
            i = start+t
            new = torch.lerp(face[row,start], face[row,start+width+1], t/(width+1))
            face[row,i] = torch.where(mask[row,i,:,None], face[row,i], new)
            mask[row,i] = True
            added[row,i] = True
    return dict(batch, face_xy=face, face_mask=mask), added


def activity_masks(batch, g, height_h, min_frames):
    shoulder = batch["pose_xyz"][:, :, [11,12], :2]
    mid = shoulder.mean(2)
    half = (shoulder[:,:,0]-mid).norm(dim=-1)
    high = (g["hand_ok"] & g["body_ok"][...,None] &
            (g["points"][...,0,1] <= (mid[...,1]+height_h*half)[...,None]))
    hands = high.sum(1) >= min_frames
    hands = hands | ~hands.any(1,keepdim=True)
    up = high.any(2)
    inside = (up.cumsum(1)>0) & (up.flip(1).cumsum(1).flip(1)>0)
    span = (inside | (up.sum(1,keepdim=True)<min_frames)) & batch["time_mask"]
    return hands, span, half


def rescore(v, g, half, plan):
    active = g["point_ok"] & (g["weights"] > 0)
    diff = g["points"][...,None,:]-g["centers"]
    ok = active[...,None] & g["rect_ok"][...,None,:]
    # E6 rectangles 1..7 in geometry correspond to channels 2..8.
    sq = diff.square().sum(-1).masked_fill(~ok,torch.inf).amin(-2)[...,1:8]
    scale = half[...,None,None].clamp_min(1e-8)*plan["sigma_h"]
    mass = v[...,2:9]
    adjusted = mass * torch.exp(-0.5*sq/scale.square())
    total = adjusted.sum(-1,keepdim=True)
    overlap = v.clone()
    change = (mass.gt(0).sum(-1,keepdim=True)>1) & (total>1e-12)
    overlap[...,2:9] = torch.where(change, adjusted/total.clamp_min(1e-12)*mass.sum(-1,keepdim=True), mass)
    inside = ((diff.abs() <= g["half"][:,:,None,None]).all(-1) & ok).any((-1,-2))
    reduce = inside & (v[...,1:].sum(-1)>0)
    return overlap, reduce


def suppress_neutral(v, reduce, factor):
    scaled = v.clone()
    scaled[...,0] *= factor
    adjusted = scaled/scaled.sum(-1,keepdim=True).clamp_min(1e-30)*v.sum(-1,keepdim=True)
    return torch.where(reduce[...,None], adjusted, v)


@torch.no_grad()
def controls(encoder, batch, plan):
    filled, added = interpolate_face(batch,plan["gap"])
    base,g = encoder.region_vectors(batch,details=True)
    repaired,g2 = encoder.region_vectors(filled,details=True)
    hand,span,half = activity_masks(batch,g,plan["height_h"],plan["min_frames"])
    positions = {}
    for use_fill, v, geom in ((False,base,g),(True,repaired,g2)):
        overlap,reduce = rescore(v,geom,half,plan)
        for name,flags in plan["conditions"].items():
            if ("fill" in flags) != use_fill:
                continue
            y = overlap if "overlap" in flags else v
            if "neutral" in flags:
                y = suppress_neutral(y,reduce,plan["neutral_factor"])
            if "hand" in flags:
                y = y*hand[:,None,:,None]
            if "time" in flags:
                y = y*span[...,None,None]
            if not torch.isfinite(y).all() or y.min()<0 or y.max()>1.00001:
                raise ValueError("Invalid region scores")
            positions[name] = y.flatten(2)
    shape,_ = hand_shape(batch,encoder.palm_epsilon)
    aux = dict(observed=g["hand_ok"], face=batch["face_mask"].all(-1), filled=added,
               action=hand[:,None].expand_as(g["hand_ok"]), key=span, half=half)
    return shape, positions, aux

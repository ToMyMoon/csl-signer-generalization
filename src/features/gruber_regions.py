"""Independent Torch implementation of the Gruber region specification.

Method reference: mhruz/ChaLearn-SLR, revision 8da15855185ae7bb873b43e1fbb8a465f8fb7f35.
No source copied. See docs/gruber_location_code_reading.md and representation_design.md.
"""
import torch
from torch import nn

from src.features.representations import hand_shape


REGIONS = ("neutral_space", "above_head", "upper_face", "eyes", "nose",
           "mouth", "lower_face", "cheeks", "ears", "neck", "shoulders",
           "chest", "waist", "arm", "other_hand")
RECTANGLES = REGIONS[1:12] + ("other_hand",)
FACE_ANCHORS = ("F27", "F29", "F66", "F8", "F3", "F13", "F40", "F41", "F46", "F47")
FACE_DEPENDENT = 7  # above_head through cheeks


def finite_or_zero(x, mask):
    good = mask & torch.isfinite(x).all(dim=-1)
    return torch.where(good[..., None], x, 0.0), good


def hand_representatives(batch, epsilon):
    """BBox center and index tip; compare four TIP–MCP lengths in a squared box."""
    xy, mask = finite_or_zero(batch["hand_xyz"][..., :2],
                              batch["hand_mask"] & batch["time_mask"][..., None,None])
    any_point = mask.any(dim=-1)
    lo = torch.where(mask[..., None], xy, torch.inf).amin(dim=-2)
    hi = torch.where(mask[..., None], xy, -torch.inf).amax(dim=-2)
    lo, hi = (torch.where(any_point[..., None], b, 0.0) for b in (lo, hi))
    side = (hi-lo).amax(dim=-1)
    hands_ok = any_point & mask[..., 0] & (side > epsilon)
    safe_side = torch.where(hands_ok, side, 1.0)
    tips, bases = [8, 12, 16, 20], [5, 9, 13, 17]
    # Original rounding and extension threshold operate in square-box units.
    distance = torch.linalg.vector_norm(xy[..., tips, :] - xy[..., bases, :], dim=-1) / safe_side[..., None]
    extended = (distance*100).round() > 50
    all_fingers_known = (mask[..., tips] & mask[..., bases]).all(dim=-1)
    pointing = hands_ok & all_fingers_known & extended[..., 0] & ~extended[..., 1:].any(dim=-1)
    tip_ok = hands_ok & mask[..., 8]
    central = (lo+hi)*0.5
    points = torch.stack((central, xy[..., 8, :]), dim=-2)
    point_ok = torch.stack((hands_ok, tip_ok), dim=-1)
    center_weight = torch.where(pointing, 0.0, 0.5).to(xy.dtype)
    weights = torch.stack((center_weight, 1-center_weight), dim=-1)
    mean = xy.sum(dim=-2) / mask.sum(dim=-1).clamp_min(1)[..., None]
    return points, point_ok, weights, mean, hands_ok


def line_distances(points, a, b, valid, epsilon):
    """Perpendicular distance to the supporting line, including its extensions."""
    vector = b-a
    length = torch.linalg.vector_norm(vector, dim=-1)
    available = valid & (length > epsilon)
    dx = points-a.unsqueeze(-2)
    cross = dx[..., 0]*vector[..., 1, None] - dx[..., 1]*vector[..., 0, None]
    distance = cross.abs()/torch.where(available, length, 1.0)[..., None]
    return torch.where(available[..., None], distance, torch.inf)


def hard_scores(inside, scores, weights):
    """Sum of in-region scores after the original weighted-zero correction."""
    weighted = scores*weights[..., None]
    return torch.where(inside, torch.where(weighted == 0, .01, weighted), 0.0).sum(dim=-2)


class GruberRegionEncoder(nn.Module):
    def __init__(self, *, smooth=False, softness=.1, epsilon=1e-8, palm_epsilon=1e-4):
        super().__init__()
        if min(float(softness), float(epsilon), float(palm_epsilon)) <= 0:
            raise ValueError("Region tolerances must be positive")
        self.smooth, self.softness, self.epsilon = smooth, float(softness), float(epsilon)
        self.palm_epsilon = float(palm_epsilon)
        # Rows match RECTANGLES. The two sides share the same extents.
        self.register_buffer("half_extents", .5*torch.tensor([
            [2, 2], [1, .5], [.35, .38], [.3, .5], [.7, .2], [1, .5],
            [.3, .8], [.3, .8], [1, .5], [1, 1], [2.5, 1.5], [1.8, 1.8],
        ], dtype=torch.float64))
        offset = torch.zeros((len(RECTANGLES), 2, 2), dtype=torch.float64)
        offset[0, :, 1] = -1.5
        offset[1, :, 1] = -.5
        offset[5, :, 1] = -.1
        offset[6, :, 0] = torch.tensor([1/6,-1/6], dtype=offset.dtype)
        offset[7, :, 0] = torch.tensor([-.6,.6], dtype=offset.dtype)
        offset[7, :, 1] = .1
        offset[8, :, 1] = -1/3
        offset[10, :, 1] = .5
        self.register_buffer("offsets", offset)
        self.register_buffer("arm_radius", torch.tensor(.3, dtype=torch.float64))
    # P05 extension begin

    def learned_ratios(self):
        """Optional (offset, side-specific half-extent, arm ratio) tensors."""
        return None
    # P05 extension end

    def geometry(self, batch):
        body, masks = finite_or_zero(batch["pose_xyz"][..., :2], batch["pose_mask"])
        face, fmask = finite_or_zero(batch["face_xy"], batch["face_mask"])
        left, right = body[..., 11, :], body[..., 12, :]
        neck = (left+right)*.5
        h = torch.linalg.vector_norm(neck-left, dim=-1)
        body_ok = masks[..., 11] & masks[..., 12] & (h > self.epsilon) & batch["time_mask"]
        scale = torch.where(body_ok, h, 1.0)
        points, point_ok, weights, hand_means, hand_ok = hand_representatives(batch, self.epsilon)
        def f(index):
            return face[..., index, :], fmask[..., index]
        # Each pair entry is (reported center, nearest-side selection anchor).
        # Ears compare shifted centers, and the cheek test compares unshifted F3/F13.
        bridge, bm = f(0)
        nose, nm = f(1)
        mouth, mm = f(2)
        chin, cm = f(3)
        cheek_l, cl = f(4)
        cheek_r, cr = f(5)
        e40, m40 = f(6)
        e41, m41 = f(7)
        e46, m46 = f(8)
        e47, m47 = f(9)
        bnose, bn = body[..., 0, :], masks[..., 0]
        bases0 = [bridge, bridge, e40, nose, mouth, chin, cheek_l, bnose, neck, right, neck]
        bases1 = [bridge, bridge, e47, nose, mouth, chin, cheek_r, bnose, neck, left, neck]
        available0 = [bm,bm,m40&m41,nm,mm,cm,cl,bn,body_ok,masks[...,12],body_ok]
        available1 = [bm,bm,m47&m46,nm,mm,cm,cr,bn,body_ok,masks[...,11],body_ok]
        offsets = self.offsets.to(body.dtype)
        # P05 extension begin
        learned = self.learned_ratios()
        initial_offsets = offsets
        if learned is not None:
            offsets, widths, arm_ratio = (x.to(body.dtype) for x in learned)
        # P05 extension end
        base = torch.stack((torch.stack(bases0, dim=-2),torch.stack(bases1, dim=-2)), dim=-3)
        # [B,T,side,region,2] for shared body/face rectangles, then append the other hand.
        shared = base+scale[..., None,None,None]*offsets[:-1].transpose(0,1)
        query0 = torch.stack([*bases0[:2],e41,*bases0[3:7],shared[...,0,7,:],*bases0[8:]],dim=-2)
        query1 = torch.stack([*bases1[:2],e46,*bases1[3:7],shared[...,1,7,:],*bases1[8:]],dim=-2)
        # P05 extension begin
        if learned is not None:
            # Keep the E6 nearest-side anchors fixed even when a rectangle moves.
            ear_queries = bnose[...,None,:]+scale[...,None,None]*initial_offsets[7]
            query0[...,7,:],query1[...,7,:] = ear_queries.unbind(dim=-2)
        # P05 extension end
        good0,good1 = (torch.stack(m,dim=-1) & body_ok[...,None] for m in (available0,available1))
        p = points[..., None, :]
        d0 = torch.linalg.vector_norm(p-query0[...,None,None,:,:],dim=-1)
        d1 = torch.linalg.vector_norm(p-query1[...,None,None,:,:],dim=-1)
        take0 = good0[...,None,None,:] & (~good1[...,None,None,:] | (d0<d1))
        centers = torch.where(take0[...,None],shared[...,0,None,None,:,:],shared[...,1,None,None,:,:])
        other = hand_means.flip(-2) + scale[...,None,None]*offsets[-1,0]
        centers = torch.cat((centers,other[...,None,None,:].expand_as(centers[...,:1,:])),dim=-2)
        other_ok = hand_ok.flip(-1)&body_ok[...,None]
        rect_ok = torch.cat(((good0|good1)[...,None,:].expand_as(centers[...,0,:-1,0]),
                             other_ok[...,None]),dim=-1)
        half = self.half_extents.to(body.dtype)*scale[...,None,None]
        # Lower face's score denominator is evaluated at the original F8 anchor.
        half_lower = half[...,5,:]
        lower_radius = torch.linalg.vector_norm(chin-(chin-half_lower),dim=-1)
        radius = torch.linalg.vector_norm(half,dim=-1)
        radius = torch.cat((radius[...,:5],lower_radius[...,None],radius[...,6:]),dim=-1)
        # Assigned left hand compares to the right arm, assigned right to the left arm.
        root, elbow, wrist = body[..., [12,11], :], body[..., [14,13], :], body[..., [16,15], :]
        ma, mb, mc = masks[..., [12,11]], masks[..., [14,13]], masks[..., [16,15]]
        arm = torch.minimum(line_distances(points,root,elbow,ma&mb,self.epsilon),
                            line_distances(points,elbow,wrist,mb&mc,self.epsilon)).clamp_max(1.0)
        # Recover availability separately because an unavailable distance is infinity.
        has_arm = ((ma&mb)&(torch.linalg.vector_norm(root-elbow,dim=-1)>self.epsilon) |
                   (mb&mc)&(torch.linalg.vector_norm(elbow-wrist,dim=-1)>self.epsilon))
        arm_ok = has_arm[...,None] & body_ok[...,None,None]
        arm = torch.where(arm_ok,arm,0.0)
        # P05 extension begin
        if learned is not None:
            # A representative point chooses a side; use that instance's own size.
            side_half = scale[...,None,None,None]*widths.transpose(0,1)
            selected = torch.where(take0[...,None],side_half[...,0,None,None,:-1,:],
                                   side_half[...,1,None,None,:-1,:])
            selected = torch.cat((selected,side_half[...,0,None,None,-1:,:].expand_as(selected[...,:1,:])),dim=-2)
            lower_half = selected[...,5,:]
            lower_center = chin[...,None,None,:]
            lower_radius = torch.linalg.vector_norm(lower_center-(lower_center-lower_half),dim=-1)
            selected_radius = torch.linalg.vector_norm(selected,dim=-1)
            selected_radius = torch.cat((selected_radius[...,:5],lower_radius[...,None],selected_radius[...,6:]),dim=-1)
            return dict(points=points,point_ok=point_ok,weights=weights,hand_ok=hand_ok,body_ok=body_ok,
                        shared=shared,centers=centers,half=half,radius=radius,rect_ok=rect_ok,
                        arm=arm,arm_ok=arm_ok,arm_scale=arm_ratio*scale,side_half=side_half,
                        selected_half=selected,selected_radius=selected_radius)
        # P05 extension end
        return dict(points=points, point_ok=point_ok, weights=weights, hand_ok=hand_ok, body_ok=body_ok,
                    shared=shared, centers=centers, half=half, radius=radius, rect_ok=rect_ok,
                    arm=arm, arm_ok=arm_ok, arm_scale=self.arm_radius.to(body.dtype)*scale)

    def score_geometry(self, g, time_mask, *, details=False):
        inside_ok = g["point_ok"][...,None] & g["rect_ok"][...,None,:]
        diff = (g["points"][...,None,:]-g["centers"]).abs()
        half = g["half"][...,None,None,:,:].clamp_min(self.epsilon)
        # P05 extension begin
# Original:         score = 1-torch.linalg.vector_norm(diff,dim=-1)/g["radius"][...,None,None,:].clamp_min(self.epsilon)
        radius = g["radius"][...,None,None,:]
        if "selected_half" in g:
            half = g["selected_half"].clamp_min(self.epsilon)
            radius = g["selected_radius"]
        score = 1-torch.linalg.vector_norm(diff,dim=-1)/radius.clamp_min(self.epsilon)
        # P05 extension end
        arm_scale = g["arm_scale"][...,None,None].clamp_min(self.epsilon)
        arm_score = 1-g["arm"]/arm_scale
        arm_ok = g["arm_ok"] & g["point_ok"]
        if self.smooth:
            gates = (((half-diff)/(self.softness*half)).sigmoid().prod(dim=-1))*inside_ok
            arm_gate = (arm_score/self.softness).sigmoid()*arm_ok
            rect = (gates*score.clamp_min(0)*g["weights"][...,None]).sum(dim=-2)
            arms = (arm_gate*arm_score.clamp_min(0)*g["weights"]).sum(dim=-1)
            # Joint absence probability; disabled and unavailable regions supply a factor of 1.
            neutral = (1-gates.amax(dim=-2)).prod(dim=-1)*(1-arm_gate.amax(dim=-1))
        else:
            p = g["points"][...,None,:]
            contained = ((p >= g["centers"]-half) & (p <= g["centers"]+half)).all(dim=-1) & inside_ok
            rect = hard_scores(contained,score.clamp_min(0),g["weights"])
            arms = hard_scores(((arm_score>0)&arm_ok)[...,None],arm_score[...,None],g["weights"]).squeeze(-1)
            neutral = (~contained.any(dim=(-1,-2)) & ~((arm_score>0)&arm_ok).any(dim=-1)).to(rect.dtype)
        # Unobserved facial geometry is not evidence for neutral signing space.
        known_face = g["rect_ok"][...,:FACE_DEPENDENT].all(dim=-1)
        neutral = torch.where(g["hand_ok"],neutral*known_face,1.0)
        waist = torch.zeros_like(neutral)
        raw = torch.cat((neutral[...,None],rect[...,:-1],waist[...,None],arms[...,None],rect[...,-1:]),dim=-1)
        total = raw.sum(dim=-1,keepdim=True)
        norm = raw / (total+self.epsilon if self.smooth else total.clamp_min(self.epsilon))
        norm = norm*time_mask[...,None,None]
        if details:
            g["neutral_known"] = known_face & g["hand_ok"]
            return norm,g
        return norm

    def region_vectors(self, batch, *, details=False):
        return self.score_geometry(self.geometry(batch), batch["time_mask"], details=details)

    def forward(self, batch):
        shape,_ = hand_shape(batch,self.palm_epsilon)
        return torch.cat((shape,self.region_vectors(batch).flatten(2)),dim=-1)


class RegionSequenceModel(nn.Module):
    """Keep the encoder in the model graph and state, including its geometry buffers."""
    def __init__(self, encoder, backbone):
        super().__init__()
        self.encoder, self.backbone = encoder, backbone

    def forward(self, batch):
        return self.backbone(self.encoder(batch),batch["time_mask"])

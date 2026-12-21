"""Precomputed static landmark geometry cache for fast, exact LearnableRegionEncoder training.

Precomputes all parameter-independent body, face, hand, and nearest-side anchor quantities once in
contiguous RAM (~45 MB for all 1,600 V2 development clips), eliminating mmap page faults and
redundant per-epoch trigonometry while matching GruberRegionEncoder/LearnableRegionEncoder forward
outputs and parameter gradients to float32 precision.
"""
import torch

from src.features.gruber_regions import (
    FACE_DEPENDENT,
    GruberRegionEncoder,
    finite_or_zero,
    hand_representatives,
    line_distances,
)


class FastRegionCache:
    """In-RAM static geometry cache for 100% equivalent smooth region vector computation."""

    def __init__(self, raw: dict, encoder: GruberRegionEncoder):
        if not encoder.smooth:
            raise ValueError("FastRegionCache is designed for smooth E6/E7/E8 region encoders")
        eps = encoder.epsilon
        self.softness = encoder.softness
        self.epsilon = eps

        time_mask = raw["time_mask"].clone()
        body, masks = finite_or_zero(raw["pose_xyz"][..., :2].clone(), raw["pose_mask"].clone())
        face, fmask = finite_or_zero(raw["face_xy"].clone(), raw["face_mask"].clone())

        left, right = body[..., 11, :], body[..., 12, :]
        neck = (left + right) * 0.5
        h = torch.linalg.vector_norm(neck - left, dim=-1)
        body_ok = masks[..., 11] & masks[..., 12] & (h > eps) & time_mask
        scale = torch.where(body_ok, h, 1.0)

        raw_local = {
            "hand_xyz": raw["hand_xyz"].clone(),
            "hand_mask": raw["hand_mask"].clone(),
            "time_mask": time_mask,
        }
        points, point_ok, weights, hand_means, hand_ok = hand_representatives(raw_local, eps)

        def f(idx):
            return face[..., idx, :], fmask[..., idx]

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
        available0 = [bm, bm, m40 & m41, nm, mm, cm, cl, bn, body_ok, masks[..., 12], body_ok]
        available1 = [bm, bm, m47 & m46, nm, mm, cm, cr, bn, body_ok, masks[..., 11], body_ok]

        init_offsets = encoder.offsets.to(body.dtype)
        base = torch.stack((torch.stack(bases0, dim=-2), torch.stack(bases1, dim=-2)), dim=-3)
        ear_queries = bnose[..., None, :] + scale[..., None, None] * init_offsets[7]
        query0 = torch.stack([*bases0[:2], e41, *bases0[3:7], ear_queries[..., 0, :], *bases0[8:]], dim=-2)
        query1 = torch.stack([*bases1[:2], e46, *bases1[3:7], ear_queries[..., 1, :], *bases1[8:]], dim=-2)

        good0, good1 = (torch.stack(m, dim=-1) & body_ok[..., None] for m in (available0, available1))
        p = points[..., None, :]
        d0 = torch.linalg.vector_norm(p - query0[..., None, None, :, :], dim=-1)
        d1 = torch.linalg.vector_norm(p - query1[..., None, None, :, :], dim=-1)
        take0 = good0[..., None, None, :] & (~good1[..., None, None, :] | (d0 < d1))

        sel_base11 = torch.where(take0[..., None], base[..., 0, None, None, :, :], base[..., 1, None, None, :, :])
        other_base = hand_means.flip(-2)[..., None, None, :].expand_as(sel_base11[..., :1, :])
        sel_base12 = torch.cat((sel_base11, other_base), dim=-2)

        other_ok = hand_ok.flip(-1) & body_ok[..., None]
        rect_ok = torch.cat(
            ((good0 | good1)[..., None, :].expand_as(sel_base11[..., 0, :, 0]), other_ok[..., None]),
            dim=-1,
        )
        inside_ok = point_ok[..., None] & rect_ok[..., None, :]

        root_a, elbow, wrist = body[..., [12, 11], :], body[..., [14, 13], :], body[..., [16, 15], :]
        ma, mb, mc = masks[..., [12, 11]], masks[..., [14, 13]], masks[..., [16, 15]]
        arm = torch.minimum(
            line_distances(points, root_a, elbow, ma & mb, eps),
            line_distances(points, elbow, wrist, mb & mc, eps),
        ).clamp_max(1.0)
        has_arm = (
            ((ma & mb) & (torch.linalg.vector_norm(root_a - elbow, dim=-1) > eps))
            | ((mb & mc) & (torch.linalg.vector_norm(elbow - wrist, dim=-1) > eps))
        )
        arm_ok = (has_arm[..., None] & body_ok[..., None, None]) & point_ok
        arm = torch.where( has_arm[..., None] & body_ok[..., None, None], arm, 0.0)

        known_face = rect_ok[..., :FACE_DEPENDENT].all(dim=-1)

        # Store contiguous tensors for fast slice indexing
        self.time_mask = time_mask.contiguous()
        self.scale = scale.contiguous()
        self.p_minus_base = (p - sel_base12).contiguous()  # [N, T, 2, 2, 12, 2]
        self.take0 = take0.contiguous()  # [N, T, 2, 2, 11]
        self.inside_ok = inside_ok.contiguous()  # [N, T, 2, 2, 12]
        self.weights = weights.contiguous()  # [N, T, 2, 2]
        self.arm = arm.contiguous()  # [N, T, 2, 2]
        self.arm_ok = arm_ok.contiguous()  # [N, T, 2, 2]
        self.hand_ok = hand_ok.contiguous()  # [N, T, 2]
        self.known_face = known_face.contiguous()  # [N, T, 2]
        self.chin = chin.contiguous()  # [N, T, 2]

    def region_vectors(self, encoder: GruberRegionEncoder, ids, end: int) -> torch.Tensor:
        """Compute [B, end, 2, 15] smooth region vectors identically to encoder.region_vectors."""
        dtype = self.scale.dtype
        learned = encoder.learned_ratios()
        if learned is None:
            offsets = encoder.offsets.to(dtype)
            widths = encoder.half_extents.to(dtype)[:, None, :].expand(-1, 2, -1)
            arm_ratio = encoder.arm_radius.to(dtype)
        else:
            offsets, widths, arm_ratio = (x.to(dtype) for x in learned)

        tmask = self.time_mask[ids, :end]
        scale = self.scale[ids, :end]  # [B, T]
        take0 = self.take0[ids, :end]  # [B, T, 2, 2, 11]
        p_minus_base = self.p_minus_base[ids, :end]  # [B, T, 2, 2, 12, 2]
        inside_ok = self.inside_ok[ids, :end]
        weights = self.weights[ids, :end]
        arm = self.arm[ids, :end]
        arm_ok = self.arm_ok[ids, :end]
        hand_ok = self.hand_ok[ids, :end]
        known_face = self.known_face[ids, :end]
        chin = self.chin[ids, :end]

        # Select side 0 vs side 1 offsets and half-extents: [11, 2] -> [B, T, 2, 2, 11, 2]
        off0, off1 = offsets[:-1, 0], offsets[:-1, 1]
        sel_off11 = torch.where(take0[..., None], off0, off1)
        off_other = offsets[-1, 0].expand_as(sel_off11[..., :1, :])
        sel_off12 = torch.cat((sel_off11, off_other), dim=-2)

        w0, w1 = widths[:-1, 0], widths[:-1, 1]
        sel_w11 = torch.where(take0[..., None], w0, w1)
        w_other = widths[-1, 0].expand_as(sel_w11[..., :1, :])
        sel_w12 = torch.cat((sel_w11, w_other), dim=-2)

        s_exp = scale[..., None, None, None, None]
        diff = (p_minus_base - s_exp * sel_off12).abs()
        selected = s_exp * sel_w12
        half = selected.clamp_min(self.epsilon)

        lower_half = selected[..., 5, :]
        lower_center = chin[..., None, None, :]
        lower_radius = torch.linalg.vector_norm(lower_center - (lower_center - lower_half), dim=-1)
        selected_radius = torch.linalg.vector_norm(selected, dim=-1)
        radius = torch.cat((selected_radius[..., :5], lower_radius[..., None], selected_radius[..., 6:]), dim=-1)

        score = 1.0 - torch.linalg.vector_norm(diff, dim=-1) / radius.clamp_min(self.epsilon)
        arm_scale = (arm_ratio * scale)[..., None, None].clamp_min(self.epsilon)
        arm_score = 1.0 - arm / arm_scale

        gates = (((half - diff) / (self.softness * half)).sigmoid().prod(dim=-1)) * inside_ok
        arm_gate = (arm_score / self.softness).sigmoid() * arm_ok
        rect = (gates * score.clamp_min(0.0) * weights[..., None]).sum(dim=-2)
        arms = (arm_gate * arm_score.clamp_min(0.0) * weights).sum(dim=-1)
        neutral = (1.0 - gates.amax(dim=-2)).prod(dim=-1) * (1.0 - arm_gate.amax(dim=-1))

        neutral = torch.where(hand_ok, neutral * known_face, 1.0)
        waist = torch.zeros_like(neutral)
        raw_vec = torch.cat((neutral[..., None], rect[..., :-1], waist[..., None], arms[..., None], rect[..., -1:]), dim=-1)
        total = raw_vec.sum(dim=-1, keepdim=True)
        norm = raw_vec / (total + self.epsilon)
        return norm * tmask[..., None, None]

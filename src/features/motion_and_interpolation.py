"""Short-gap intra-clip landmark interpolation and signer-invariant motion/bilateral features.

Covers all 5 phonological cues highlighted in the Midterm PPT (Slide 3):
  1. Hand shape (168d local palm-normalized coordinates + masks)
  2. Hand motion (126d finger articulation velocity + 12d body-normalized whole-hand velocity/accel)
  3. Hand orientation (12d 3D palm normal and palm-to-index unit direction vectors)
  4. Two-hand relationship (8d bilateral hand-to-hand relative vector, distance, and approaching speed)
  5. Body-relative semantic location (30d fixed or learnable region vector, concatenated downstream)
Plus 2d short-gap interpolation indicator flags = 328d non-region base (+ 30d regions = 358d).
"""
import torch

from src.features.representations import (
    LEFT_SHOULDER,
    MIDDLE_MCP,
    RIGHT_SHOULDER,
    WRIST,
    body_centers,
    hand_shape,
    image_centers,
)

INDEX_MCP, PINKY_MCP = 5, 17


def interpolate_short_gaps(coords: torch.Tensor, mask: torch.Tensor, time_mask: torch.Tensor, max_gap: int = 3):
    """Linearly interpolate interior missing runs of length 1..max_gap strictly within real frames.

    Never extrapolates at clip start/end or across padded frames.
    Returns: (interp_coords, interp_mask, was_interpolated_mask)
    """
    if max_gap not in (1, 2, 3):
        raise ValueError("Supported max_gap is 1, 2, or 3")
    valid = (mask & time_mask.view(time_mask.shape[0], time_mask.shape[1], *([1] * (mask.ndim - 2)))
             & torch.isfinite(coords).all(dim=-1))
    clean = torch.where(valid[..., None], coords, 0.0)
    out = clean.clone()
    out_mask = valid.clone()
    was_interp = torch.zeros_like(valid)
    T = coords.shape[1]

    # Gap length 1: [t-1 valid, t missing, t+1 valid]
    if T >= 3:
        hit = valid[:, :-2] & (~valid[:, 1:-1]) & valid[:, 2:]
        interp_val = 0.5 * clean[:, :-2] + 0.5 * clean[:, 2:]
        out[:, 1:-1] = torch.where(hit[..., None], interp_val, out[:, 1:-1])
        out_mask[:, 1:-1] = out_mask[:, 1:-1] | hit
        was_interp[:, 1:-1] = was_interp[:, 1:-1] | hit

    # Gap length 2: [s-1 valid, s missing, s+1 missing, s+2 valid]
    if max_gap >= 2 and T >= 4:
        hit2 = valid[:, :-3] & (~valid[:, 1:-2]) & (~valid[:, 2:-1]) & valid[:, 3:]
        v1 = (2.0 / 3.0) * clean[:, :-3] + (1.0 / 3.0) * clean[:, 3:]
        v2 = (1.0 / 3.0) * clean[:, :-3] + (2.0 / 3.0) * clean[:, 3:]
        out[:, 1:-2] = torch.where(hit2[..., None], v1, out[:, 1:-2])
        out[:, 2:-1] = torch.where(hit2[..., None], v2, out[:, 2:-1])
        out_mask[:, 1:-2] = out_mask[:, 1:-2] | hit2
        out_mask[:, 2:-1] = out_mask[:, 2:-1] | hit2
        was_interp[:, 1:-2] = was_interp[:, 1:-2] | hit2
        was_interp[:, 2:-1] = was_interp[:, 2:-1] | hit2

    # Gap length 3: [s-1 valid, s..s+2 missing, s+3 valid]
    if max_gap >= 3 and T >= 5:
        hit3 = valid[:, :-4] & (~valid[:, 1:-3]) & (~valid[:, 2:-2]) & (~valid[:, 3:-1]) & valid[:, 4:]
        v1 = 0.75 * clean[:, :-4] + 0.25 * clean[:, 4:]
        v2 = 0.50 * clean[:, :-4] + 0.50 * clean[:, 4:]
        v3 = 0.25 * clean[:, :-4] + 0.75 * clean[:, 4:]
        out[:, 1:-3] = torch.where(hit3[..., None], v1, out[:, 1:-3])
        out[:, 2:-2] = torch.where(hit3[..., None], v2, out[:, 2:-2])
        out[:, 3:-1] = torch.where(hit3[..., None], v3, out[:, 3:-1])
        out_mask[:, 1:-3] = out_mask[:, 1:-3] | hit3
        out_mask[:, 2:-2] = out_mask[:, 2:-2] | hit3
        out_mask[:, 3:-1] = out_mask[:, 3:-1] | hit3
        was_interp[:, 1:-3] = was_interp[:, 1:-3] | hit3
        was_interp[:, 2:-2] = was_interp[:, 2:-2] | hit3
        was_interp[:, 3:-1] = was_interp[:, 3:-1] | hit3

    return out, out_mask, was_interp


def interpolate_raw_batch(raw: dict, max_gap: int = 3) -> tuple[dict, torch.Tensor]:
    """Return a new raw dict with <=max_gap interpolated hand, pose, and face landmarks."""
    tmask = raw["time_mask"]
    h_xyz, h_mask, h_interp = interpolate_short_gaps(raw["hand_xyz"], raw["hand_mask"], tmask, max_gap=max_gap)
    p_xyz, p_mask, _ = interpolate_short_gaps(raw["pose_xyz"], raw["pose_mask"], tmask, max_gap=max_gap)
    out = dict(raw, hand_xyz=h_xyz, hand_mask=h_mask, pose_xyz=p_xyz, pose_mask=p_mask)
    if "face_xy" in raw:
        f_xy, f_mask, _ = interpolate_short_gaps(raw["face_xy"], raw["face_mask"], tmask, max_gap=max_gap)
        out.update(face_xy=f_xy, face_mask=f_mask)
    hand_was_interp = h_interp.any(dim=-1).to(h_xyz.dtype)  # [N, T, 2]
    return out, hand_was_interp


def compute_palm_orientation(hand_xyz: torch.Tensor, valid_points: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Compute [N, T, 12] scale-invariant 3D palm direction and palm normal unit vectors."""
    ok = valid_points[..., WRIST] & valid_points[..., INDEX_MCP] & valid_points[..., PINKY_MCP]
    p0 = hand_xyz[..., WRIST, :]
    v_idx = hand_xyz[..., INDEX_MCP, :] - p0
    v_pnk = hand_xyz[..., PINKY_MCP, :] - p0

    idx_norm = torch.linalg.vector_norm(v_idx, dim=-1, keepdim=True).clamp_min(eps)
    u_dir = v_idx / idx_norm

    normal = torch.linalg.cross(v_idx, v_pnk, dim=-1)
    n_norm = torch.linalg.vector_norm(normal, dim=-1, keepdim=True)
    ok_norm = ok & (n_norm.squeeze(-1) > eps) & (torch.linalg.vector_norm(v_idx, dim=-1) > eps)
    u_norm = normal / n_norm.clamp_min(eps)

    orient = torch.cat((u_dir, u_norm), dim=-1)  # [N, T, 2, 6]
    orient = torch.where(ok_norm[..., None], orient, 0.0)
    return orient.flatten(2)  # [N, T, 12]


def build_non_region_motion_features(
    raw: dict,
    palm_epsilon: float = 1e-4,
    shoulder_epsilon: float = 1e-4,
    use_interpolation: bool = True,
    max_gap: int = 3,
) -> tuple[torch.Tensor, dict]:
    """Precompute [N, T, 328] signer-invariant hand shape + motion + orientation + bilateral features.

    Also returns the (interpolated or original) raw dict so region encoders see consistent landmarks.
    """
    tmask = raw["time_mask"]
    if use_interpolation:
        proc_raw, hand_interp_flag = interpolate_raw_batch(raw, max_gap=max_gap)
    else:
        proc_raw = raw
        hand_interp_flag = torch.zeros((*tmask.shape, 2), dtype=raw["hand_xyz"].dtype, device=tmask.device)

    # 1. Local hand shape: [N, T, 168] (126 coords + 42 point masks)
    shape_vec, valid_pts = hand_shape(proc_raw, palm_epsilon)
    shape_coords = shape_vec[..., :126].view(*tmask.shape, 2, 21, 3)

    # 2. Local finger articulation velocity: [N, T, 126]
    d_shape = torch.zeros_like(shape_coords)
    both_pts_ok = valid_pts[:, 1:] & valid_pts[:, :-1]
    diff_s = (shape_coords[:, 1:] - shape_coords[:, :-1]).clamp(-3.0, 3.0)
    d_shape[:, 1:] = torch.where(both_pts_ok[..., None], diff_s, 0.0)
    d_shape_flat = d_shape.flatten(2)  # [N, T, 126]

    # 3. 3D palm orientation unit vectors: [N, T, 12]
    orient_flat = compute_palm_orientation(proc_raw["hand_xyz"], valid_pts)

    # 4. Body-normalized whole-hand velocity & acceleration (no static coordinate offset!): [N, T, 12]
    img_c, c_mask = image_centers(proc_raw, valid_pts)
    rel_c, r_ok = body_centers(proc_raw, img_c, c_mask, shoulder_epsilon)  # [N, T, 2, 2], [N, T, 2]

    vel = torch.zeros_like(rel_c)
    v_ok = torch.zeros_like(r_ok)
    v_ok[:, 1:] = r_ok[:, 1:] & r_ok[:, :-1]
    vel[:, 1:] = torch.where(v_ok[:, 1:, :, None], (rel_c[:, 1:] - rel_c[:, :-1]).clamp(-2.0, 2.0), 0.0)
    speed = torch.linalg.vector_norm(vel, dim=-1)  # [N, T, 2]

    acc = torch.zeros_like(rel_c)
    a_ok = torch.zeros_like(r_ok)
    a_ok[:, 1:] = v_ok[:, 1:] & v_ok[:, :-1]
    acc[:, 1:] = torch.where(a_ok[:, 1:, :, None], (vel[:, 1:] - vel[:, :-1]).clamp(-2.0, 2.0), 0.0)

    whole_motion = torch.cat(
        (vel.flatten(2), speed, v_ok.to(vel.dtype), acc.flatten(2)), dim=-1
    )  # 4 + 2 + 2 + 4 = 12 dims

    # 5. Bilateral hand-to-hand relative vector, distance, wrist offset & relative speed: [N, T, 8]
    both_hands = r_ok[..., 0] & r_ok[..., 1]  # [N, T]
    rel_xy = torch.where(both_hands[..., None], (rel_c[..., 1, :] - rel_c[..., 0, :]).clamp(-4.0, 4.0), 0.0)
    rel_dist = torch.where(both_hands, torch.linalg.vector_norm(rel_xy, dim=-1), 0.0)[..., None]

    # Shoulder-normalized wrist-to-wrist vector
    shoulders = proc_raw["pose_xyz"][..., [LEFT_SHOULDER, RIGHT_SHOULDER], :2]
    sh_w = torch.linalg.vector_norm(shoulders[..., 0, :] - shoulders[..., 1, :], dim=-1)
    sh_ok = (tmask & proc_raw["pose_mask"][..., [LEFT_SHOULDER, RIGHT_SHOULDER]].all(dim=-1)
             & torch.isfinite(shoulders).all(dim=(-1, -2)) & (sh_w >= shoulder_epsilon))
    sorted_w = torch.where(sh_ok, sh_w, torch.inf).sort(dim=1).values
    cnt = sh_ok.sum(dim=1, keepdim=True)
    med_w = torch.where(
        cnt > 0,
        0.5 * (sorted_w.gather(1, ((cnt - 1) // 2).clamp_min(0)) + sorted_w.gather(1, cnt // 2)),
        1.0,
    )
    wrists_ok = valid_pts[..., 0, WRIST] & valid_pts[..., 1, WRIST] & (cnt > 0)
    wrist_diff = (proc_raw["hand_xyz"][..., 1, WRIST, :2] - proc_raw["hand_xyz"][..., 0, WRIST, :2]) / med_w[..., None]
    wrist_rel = torch.where(wrists_ok[..., None], wrist_diff.clamp(-4.0, 4.0), 0.0)

    d_rel = torch.zeros_like(rel_xy)
    both_seq = both_hands[:, 1:] & both_hands[:, :-1]
    d_rel[:, 1:] = torch.where(both_seq[..., None], (rel_xy[:, 1:] - rel_xy[:, :-1]).clamp(-2.0, 2.0), 0.0)

    bilateral = torch.cat(
        (rel_xy, rel_dist, wrist_rel, d_rel, both_hands[..., None].to(vel.dtype)), dim=-1
    )  # 2 + 1 + 2 + 2 + 1 = 8 dims

    features = torch.cat(
        (shape_vec, d_shape_flat, orient_flat, whole_motion, bilateral, hand_interp_flag), dim=-1
    )  # 168 + 126 + 12 + 12 + 8 + 2 = 328 dims
    features = torch.where(tmask[..., None], features, 0.0)
    if not torch.isfinite(features).all():
        raise ValueError("Nonfinite motion/bilateral features generated")
    return features.contiguous(), proc_raw

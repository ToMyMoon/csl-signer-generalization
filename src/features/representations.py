"""Convert a padded batch of raw landmarks to a per-frame representation."""
from dataclasses import dataclass
# P03 extension begin
from functools import partial
import math
# P03 extension end
from typing import Callable

import torch
# P03 extension begin
from torch.nn.functional import one_hot
# P03 extension end


def e0_hand_image_xyz(batch):
    """Assigned hand image xyz (126), then its point-validity bits (42)."""
    xyz, hand_mask, time_mask = (batch[k] for k in ("hand_xyz", "hand_mask", "time_mask"))
    if xyz.ndim != 5 or xyz.shape[2:] != (2, 21, 3) or hand_mask.shape != xyz.shape[:-1]:
        raise ValueError("Expected [B,T,2,21,3] hand points and matching point masks")
    if hand_mask.dtype != torch.bool or time_mask.dtype != torch.bool or time_mask.shape != xyz.shape[:2]:
        raise ValueError("Invalid point or temporal mask")
    valid = hand_mask & time_mask[:, :, None, None]
    xyz = torch.where(valid[..., None], xyz, 0.0)
    return torch.cat((xyz.flatten(2), valid.to(xyz.dtype).flatten(2)), dim=-1)


@dataclass(frozen=True)
class Representation:
    size: int
    transform: Callable


REPRESENTATIONS = {"e0_hand_image_xyz": Representation(168, e0_hand_image_xyz)}


# P03 extension begin
WRIST, MIDDLE_MCP = 0, 9
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12


def hand_shape(batch, palm_epsilon):
    """S = (p - wrist) / ||(middle MCP - wrist)_xy||, for x, y and z."""
    xyz = batch["hand_xyz"]
    mask = batch["hand_mask"] & batch["time_mask"][:, :, None, None]
    mask = mask & torch.isfinite(xyz).all(dim=-1)
    wrist = xyz[..., WRIST:WRIST+1, :]
    delta = xyz - wrist
    palm = torch.linalg.vector_norm(delta[..., MIDDLE_MCP, :2], dim=-1)
    whole_hand = mask[..., WRIST] & mask[..., MIDDLE_MCP] & (palm >= palm_epsilon)
    scale = torch.where(whole_hand, palm, 1.0)
    valid = mask & whole_hand[..., None]
    relative = torch.where(valid[..., None], delta / scale[..., None, None], 0.0)
    return torch.cat((relative.flatten(2), valid.to(xyz.dtype).flatten(2)), dim=-1), valid


def image_centers(batch, valid):
    """Center of the xy bounding box over available points from the 21 landmarks."""
    xy = batch["hand_xyz"][..., :2]
    present = valid.any(dim=-1)
    lo = torch.where(valid[..., None], xy, torch.inf).amin(dim=-2)
    hi = torch.where(valid[..., None], xy, -torch.inf).amax(dim=-2)
    lo, hi = (torch.where(present[..., None], bound, 0.0) for bound in (lo, hi))
    return (lo + hi) * 0.5, present


def body_centers(batch, centers, center_valid, shoulder_epsilon):
    """(hand center - frame shoulder midpoint) / sequence median shoulder width."""
    shoulders = batch["pose_xyz"][..., [LEFT_SHOULDER, RIGHT_SHOULDER], :2]
    width = torch.linalg.vector_norm(shoulders[..., 0, :] - shoulders[..., 1, :], dim=-1)
    valid_frame = (batch["time_mask"] & batch["pose_mask"][..., [LEFT_SHOULDER, RIGHT_SHOULDER]].all(dim=-1)
                   & torch.isfinite(shoulders).all(dim=(-1, -2)) & (width >= shoulder_epsilon))
    sorted_widths = torch.where(valid_frame, width, torch.inf).sort(dim=1).values
    count = valid_frame.sum(dim=1, keepdim=True)
    # For an even number of valid frames, average the two middle widths.
    low = sorted_widths.gather(1, ((count-1)//2).clamp_min(0))
    high = sorted_widths.gather(1, count//2)
    scale = torch.where(count > 0, (low + high) * 0.5, 1.0)
    midpoint = shoulders.mean(dim=-2)
    valid = center_valid & valid_frame[..., None] & (count > 0)[..., None]
    relative = (centers - midpoint[..., None, :]) / scale[..., None, None]
    return torch.where(valid[..., None], relative, 0.0), valid


def position_grid(relative, valid, bins, x_range, y_range):
    """Uniform bins with a row-major index (y * bins + x) and edge clipping."""
    low = relative.new_tensor((x_range[0], y_range[0]))
    high = relative.new_tensor((x_range[1], y_range[1]))
    bins_xy = ((relative-low)/(high-low)*bins).clamp(0, bins-1).floor().long()
    index = bins_xy[..., 1] * bins + bins_xy[..., 0]
    return one_hot(index, num_classes=bins*bins).to(relative.dtype) * valid[..., None]


def shape_and_position(batch, mode, palm_epsilon, shoulder_epsilon=1e-4,
                       bins=None, x_range=None, y_range=None):
    shape, valid = hand_shape(batch, palm_epsilon)
    if mode == "e1_hand_shape":
        return shape
    centers, mask = image_centers(batch, valid)
    if mode != "e2_shape_image_pos":
        centers, mask = body_centers(batch, centers, mask, shoulder_epsilon)
    if mode == "e4_shape_grid_pos":
        centers = position_grid(centers, mask, bins, x_range, y_range)
    return torch.cat((shape, centers.flatten(2), mask.to(shape.dtype)), dim=-1)


def positive_epsilon(config, name):
    epsilon = float(config.get(name, 1e-4))
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"Invalid {name}")
    return epsilon


def position_representation(config):
    mode = config["name"]
    params = dict(mode=mode, palm_epsilon=positive_epsilon(config, "palm_epsilon"))
    size = 168 if mode == "e1_hand_shape" else 174
    if mode in ("e3_shape_body_pos", "e4_shape_grid_pos"):
        params["shoulder_epsilon"] = positive_epsilon(config, "shoulder_epsilon")
    if mode == "e4_shape_grid_pos":
        bins = config["bins"]
        if type(bins) is not int or bins < 1:
            raise ValueError("Grid bins must be a positive integer")
        for name in ("x_range", "y_range"):
            low, high = map(float, config[name])
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"Invalid {name}")
            params[name] = (low, high)
        params["bins"] = bins
        size = 168 + 2*bins*bins + 2
    return Representation(size, partial(shape_and_position, **params))


POSITION_NAMES = ("e1_hand_shape", "e2_shape_image_pos", "e3_shape_body_pos", "e4_shape_grid_pos")

# P03 extension end
def representation_for(config):
    name = config["name"]
    # P05 extension begin
    if name in ("e7_learnable_regions", "e8_symmetric_regions"):
        from src.features.learnable_regions import LearnableRegionEncoder
        return Representation(198, LearnableRegionEncoder(
            softness=config["softness"], epsilon=config["geometry_epsilon"],
            palm_epsilon=config["palm_epsilon"], **config["learnable"]))
    # P05 extension end
    # P04 extension begin
    if name in ("e5_gruber_hard", "e6_gruber_smooth"):
        from src.features.gruber_regions import GruberRegionEncoder
        return Representation(198, GruberRegionEncoder(
            smooth=name == "e6_gruber_smooth", softness=config["softness"],
            epsilon=config["geometry_epsilon"], palm_epsilon=config["palm_epsilon"]))
    # P04 extension end
    # P03 extension begin
    if name in POSITION_NAMES:
        return position_representation(config)
    # P03 extension end
    if name not in REPRESENTATIONS:
        raise ValueError(f"Unknown representation: {name}")
    return REPRESENTATIONS[name]

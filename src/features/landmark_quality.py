"""Represent detector output without confusing missing points with real zeros."""

import numpy as np


def pack_landmarks(groups, slots, points, visibility_threshold=None, presence_threshold=None):
    """Return float32 image-relative xyz and masks; hand slots are detection order.

    Missing/invalid coordinates stay NaN. A finite point is not necessarily visible
    or correctly located. Hand models do not expose point-wise confidence here.
    Pose/hand z have different origins and must not be fused as one 3D system.
    """
    if len(groups) > slots:
        raise ValueError("Too many detected groups")
    xyz = np.full((slots, points, 3), np.nan, dtype=np.float32)
    visibility = np.full((slots, points), np.nan, dtype=np.float32)
    presence = np.full((slots, points), np.nan, dtype=np.float32)
    detected = np.zeros(slots, dtype=bool)
    for slot, group in enumerate(groups):
        if len(group) != points:
            raise ValueError("Unexpected landmark count")
        detected[slot] = True
        for index, point in enumerate(group):
            xyz[slot, index] = [point.x, point.y, point.z]
            for field, array in (("visibility", visibility), ("presence", presence)):
                value = getattr(point, field, None)
                if value is not None:
                    array[slot, index] = value
    finite = np.isfinite(xyz).all(axis=-1)
    in_frame = finite & (xyz[..., :2] >= 0).all(axis=-1) & (xyz[..., :2] <= 1).all(axis=-1)
    usable = in_frame.copy()
    if visibility_threshold is not None:
        usable &= np.isfinite(visibility) & (visibility >= visibility_threshold)
    if presence_threshold is not None:
        usable &= np.isfinite(presence) & (presence >= presence_threshold)
    return dict(xyz=xyz, visibility=visibility, presence=presence,
                detected=detected, finite=finite, in_frame=in_frame, usable=usable)

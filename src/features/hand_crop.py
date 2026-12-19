"""A single square ROI covering usable pose wrists; no inferred hand identity."""
from types import SimpleNamespace
import math
import numpy as np


def wrist_crop_box(pose, size, margin_shoulder_widths, min_side_pixels):
    width, height = size
    if margin_shoulder_widths <= 0 or min_side_pixels <= 0:
        raise ValueError('Crop margin and minimum side must be positive')
    xy = pose['xyz'][0, :, :2] * [width, height]
    valid = pose['usable'][0] & np.isfinite(xy).all(axis=1)
    full = (0, 0, width, height)
    if not valid[[11, 12]].all():
        return full, 'fallback_no_shoulders'
    shoulder = np.linalg.norm(xy[11] - xy[12])
    if shoulder <= 1e-6:
        return full, 'fallback_degenerate_shoulders'
    wrists = xy[[15, 16]][valid[[15, 16]]]
    if len(wrists) == 0:
        return full, 'fallback_no_wrists'
    low, high = wrists.min(axis=0), wrists.max(axis=0)
    side = max(min_side_pixels, math.ceil(float((high-low).max() + 2*margin_shoulder_widths*shoulder)))
    if side >= max(width, height):
        return full, 'fallback_large_roi'
    center = (low+high)/2
    x, y = math.floor(center[0]-side/2), math.floor(center[1]-side/2)
    # PIL crop pads outside-image areas black: keep the square and exact offset.
    return (x, y, x+side, y+side), 'wrist_roi'


def restore_landmarks(groups, box, size):
    """Restore normalized xy; scale wrist-relative z by crop/full image width.

    z remains a model-relative quantity, not metric depth or pose depth.
    Never clip coordinates: the existing packer marks outside points unusable.
    """
    x0, y0, x1, y1 = box
    width, height = size
    if min(width, height, x1-x0, y1-y0) <= 0:
        raise ValueError('Invalid crop/image dimensions')
    return [[SimpleNamespace(x=(p.x*(x1-x0)+x0)/width,
                             y=(p.y*(y1-y0)+y0)/height,
                             z=p.z*(x1-x0)/width) for p in group] for group in groups]

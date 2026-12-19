"""Conservative per-frame pose-guided hand assignment for diagnostics only."""

from itertools import product
import numpy as np


def assign_hands(hand_xy, hand_valid, pose_xy, pose_valid, max_distance=.75, margin=.15):
    """Map detection indices to pose-defined L/R wrists, rejecting ambiguity.

    Distances use image pixels divided by shoulder width. This matching rule is
    not a validated anatomical label or a body-relative recognition feature.
    It never imputes missing hands or propagates identity across frames.
    """
    assignment = np.full(2, -1, dtype=np.int64)
    distances = np.full((len(hand_xy), 2), np.nan)
    if not pose_valid[[11, 12]].all():
        return assignment, distances, "no_shoulders"
    scale = np.linalg.norm(pose_xy[11] - pose_xy[12])
    if not np.isfinite(scale) or scale <= 1e-6:
        return assignment, distances, "degenerate_shoulders"
    for detection, xy in enumerate(hand_xy):
        if not hand_valid[detection] or not np.isfinite(xy).all():
            continue
        for side, wrist in enumerate((15, 16)):
            if pose_valid[wrist] and np.isfinite(pose_xy[wrist]).all():
                distances[detection, side] = np.linalg.norm(xy - pose_xy[wrist]) / scale
    options = []
    for sides in product((-1, 0, 1), repeat=len(hand_xy)):
        used = [s for s in sides if s >= 0]
        if len(used) != len(set(used)):
            continue
        values = [distances[d, s] for d, s in enumerate(sides) if s >= 0]
        if any(not np.isfinite(v) or v > max_distance for v in values):
            continue
        options.append((len(used), sum(values), sides))
    options.sort(key=lambda candidate: (-candidate[0], candidate[1]))
    best = options[0]
    if best[0] == 0:
        return assignment, distances, "no_match"
    if len(options) > 1 and options[1][0] == best[0] and options[1][1] - best[1] < margin:
        return assignment, distances, "ambiguous"
    for detection, side in enumerate(best[2]):
        if side >= 0:
            assignment[side] = detection
    return assignment, distances, "assigned"


def longest_missing(valid):
    longest = current = 0
    for value in valid:
        current = 0 if value else current + 1
        longest = max(longest, current)
    return longest


def validate_sequence(records):
    """Reject partial/duplicate/out-of-order sequences before continuity analysis."""
    if not records:
        raise ValueError("Empty sequence")
    n = records[0]["sequence_frames"]
    if any(r["sequence"] != records[0]["sequence"] or r["sequence_frames"] != n for r in records):
        raise ValueError("Mixed sequence metadata")
    if [r["frame_index"] for r in records] != list(range(n)):
        raise ValueError("Sequence is partial, duplicated or out of order")

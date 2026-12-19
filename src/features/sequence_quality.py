"""Coverage and structural checks, never ground-truth detector accuracy."""
from collections import Counter, defaultdict
import numpy as np

from src.features.hand_assignment import validate_sequence


def validate_pool(records, config):
    groups = defaultdict(list)
    for record in records:
        parts = record["sequence"].replace("\\", "/").split("/")
        if len(parts) != 3 or parts[1] != config["view"]:
            raise ValueError("Unexpected sequence/view in development pool")
        groups[record["sequence"]].append(record)
    for rows in groups.values():
        validate_sequence(rows)
    signers = {s.replace("\\", "/").split("/")[0] for s in groups}
    classes = {s.replace("\\", "/").split("/")[2] for s in groups}
    if (len(records), len(groups), len(classes), signers) != (
            config["expected_frames"], config["expected_sequences"],
            config["expected_classes"], set(config["expected_signers"])):
        raise ValueError("Development pool differs from the declared scope")
    if len(groups) != len(signers)*len(classes):
        raise ValueError("Incomplete participant/class combinations")


def validate_arrays(arrays, n):
    for prefix, slots, points in (("hand", 2, 21), ("pose", 1, 33)):
        xyz = arrays[f"{prefix}_xyz"]
        detected = arrays[f"{prefix}_detected"]
        if xyz.shape != (n, slots, points, 3) or xyz.dtype != np.float32:
            raise ValueError("Invalid coordinate shape or dtype")
        if detected.shape != (n, slots) or detected.dtype != bool:
            raise ValueError("Invalid detection mask")
        for field in ("finite", "in_frame", "usable"):
            value = arrays[f"{prefix}_{field}"]
            if value.shape != (n, slots, points) or value.dtype != bool:
                raise ValueError("Invalid point mask")
        finite = np.isfinite(xyz).all(axis=-1)
        in_frame = finite & (xyz[..., :2]>=0).all(axis=-1) & (xyz[..., :2]<=1).all(axis=-1)
        if not np.array_equal(finite, arrays[f"{prefix}_finite"]) or not np.array_equal(in_frame, arrays[f"{prefix}_in_frame"]):
            raise ValueError("Coordinate bounds disagree with masks")
        if (arrays[f"{prefix}_usable"] & ~in_frame).any():
            raise ValueError("An unusable coordinate was marked usable")
        if not np.isnan(xyz[~detected]).all() or arrays[f"{prefix}_usable"][~detected].any():
            raise ValueError("Missing detections must remain NaN/false")


def coverage(indices, records, arrays, assignment):
    """Count outputs; one-handed signs must not be labelled errors from these counts."""
    ids = np.asarray(indices, dtype=int)
    raw = arrays["hand_detected"][ids].sum(axis=1)
    accepted = assignment[ids] >= 0
    assigned_count = accepted.sum(axis=1)
    pose_mask = arrays["pose_usable"][ids, 0]
    full_hand = arrays["hand_usable"][ids].all(axis=2) & arrays["hand_detected"][ids]
    return dict(frames=len(ids), raw_zero=int((raw==0).sum()), raw_one=int((raw==1).sum()),
                raw_two=int((raw==2).sum()), pose_detected=int(arrays["pose_detected"][ids].any(axis=1).sum()),
                shoulders_usable=int(pose_mask[:, [11,12]].all(axis=1).sum()),
                torso_anchors_usable=int(pose_mask[:, [11,12,23,24]].all(axis=1).sum()),
                pose_wrists_both_usable=int(pose_mask[:, [15,16]].all(axis=1).sum()),
                detected_hands=int(raw.sum()), fully_in_frame_detected_hands=int(full_hand.sum()),
                assigned_zero=int((assigned_count==0).sum()), assigned_one=int((assigned_count==1).sum()),
                assigned_two=int((assigned_count==2).sum()), assigned_left=int(accepted[:,0].sum()),
                assigned_right=int(accepted[:,1].sum()),
                raw_two_but_not_both_assigned=int(((raw==2)&(assigned_count<2)).sum()))

"""Training-only transformations on original hand and body landmark sequences."""
import numpy as np


TIME_FIELDS = (
    "hand_xyz", "hand_mask", "hand_valid", "pose_xyz", "pose_mask", "time_mask",
    "source_indices", "source_rows", "side_to_detection",
)


def augment_sequence(sample, config, rng):
    """One shared spatial transform, nearest-frame speed jitter, then frame drop."""
    if not config["enabled"]:
        return sample
    n = len(sample["time_mask"])
    if not sample["time_mask"].all() or n == 0:
        raise ValueError("Augmentation must precede padding and use complete sequences")
    speed = rng.uniform(1 - config["speed_jitter"], 1 + config["speed_jitter"])
    length = max(1, int(round(n / speed)))
    indices = np.rint(np.linspace(0, n - 1, length)).astype(np.int64)
    keep = rng.random(length) >= config["frame_drop_probability"]
    if not keep.any():
        keep[rng.integers(length)] = True
    indices = indices[keep]
    result = dict(sample)
    for key in TIME_FIELDS:
        result[key] = sample[key][indices]
    # P04 extension begin
    if "face_xy" in sample:
        result["face_xy"] = sample["face_xy"][indices]
        result["face_mask"] = sample["face_mask"][indices]
    # P04 extension end

    scale = rng.uniform(1 - config["scale_jitter"], 1 + config["scale_jitter"])
    angle = np.deg2rad(rng.uniform(-config["rotation_degrees"], config["rotation_degrees"]))
    cosine, sine = np.cos(angle), np.sin(angle)
    matrix = np.array([[cosine, sine], [-sine, cosine]], dtype=np.float32) * scale
    shift = rng.uniform(-config["translation"], config["translation"], 2).astype(np.float32)
    for name in ("hand", "pose"):
        xyz, mask = result[f"{name}_xyz"], result[f"{name}_mask"]
        xyz[..., :2] = (xyz[..., :2] - 0.5) @ matrix + 0.5 + shift
        xyz[..., 2] *= scale
        xyz[~mask] = 0
    # P04 extension begin
    if "face_xy" in result:
        face, mask = result["face_xy"], result["face_mask"]
        face[...] = (face-0.5) @ matrix + 0.5 + shift
        face[~mask] = 0
    # P04 extension end
    return result

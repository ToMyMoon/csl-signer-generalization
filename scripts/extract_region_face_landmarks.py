"""Audit the face detector on fixed V1 training data and publish a separate V2 face bundle if accepted."""
import argparse
import json
from pathlib import Path
import sys
import time

import mediapipe as mp
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_position_range import POSITION_CONFIG, read_frozen_backbone
from src.features.representations import body_centers, hand_shape, image_centers
from src.training.baseline import ProtocolData, read_config, output_path
from src.training.sanity import sha, write_json


def training_rows_and_near_face(data):
    _, split = data.samples(None, "train")
    assert split["samples"] == 282 and data.version == "V1"
    dataset, _ = data.selections(None, "train")
    cfg = read_config(POSITION_CONFIG)
    rows = []
    near = []
    from src.training.baseline import tensors
    samples, _ = data.samples(None, "train")
    for start in range(0, len(samples), 32):
        batch_samples = samples[start:start+32]
        batch = tensors(batch_samples)
        _, valid = hand_shape(batch, cfg["palm_epsilon"])
        center, present = image_centers(batch, valid)
        xy, mask = body_centers(batch, center, present, cfg["shoulder_epsilon"])
        near_frame = (mask & (xy[..., 1] < .3)).any(dim=-1)
        for i, sample in enumerate(batch_samples):
            rows.extend(dataset.groups[sample["sample_id"]])
            near.extend(near_frame[i, :sample["original_length"]].tolist())
    if len(rows) != 4654 or len(set(rows)) != 4654:
        raise ValueError("The audit must use exactly the fixed 4,654 training frames")
    return np.array(rows), np.array(near), split


def detect(detector, rows, records, points, valid):
    since = time.perf_counter()
    for i, row in enumerate(rows, 1):
        with Image.open(ROOT / records[row]["path"]) as img:
            pixels = np.asarray(img.convert("RGB"))
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
        if result.face_landmarks:
            coords = np.asarray([(p.x, p.y) for p in result.face_landmarks[0]], dtype=np.float32)
            if coords.shape != (478, 2):
                raise ValueError("Unexpected face landmark count")
            mask = np.isfinite(coords).all(axis=-1) & ((coords >= 0) & (coords <= 1)).all(axis=-1)
            points[row] = np.where(mask[:, None], coords, 0)
            valid[row] = mask
        if i % 1000 == 0:
            print(f"Automatic face processing: {i}/{len(rows)}", flush=True)
    return time.perf_counter() - since


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = output_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frozen = read_frozen_backbone()
    torch.set_num_threads(frozen["training"]["num_threads"])
    data = ProtocolData(frozen)
    root = ROOT / data.protocol["feature_dir"]
    records = json.loads((root/"records.json").read_text(encoding="utf-8"))
    selected, near, split = training_rows_and_near_face(data)
    if not near.any():
        raise ValueError("Near-face subset is empty")
    points = np.zeros((len(records), 478, 2), dtype=np.float32)
    valid = np.zeros((len(records), 478), dtype=bool)
    model = (ROOT / args.model).resolve()
    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model), delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE, num_faces=1,
        min_face_detection_confidence=.5, min_face_presence_confidence=.5,
    )
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as detector:
        seconds = detect(detector, selected, records, points, valid)
        hit = valid[selected].any(axis=1)
        rate, near_rate = float(hit.mean()), float(hit[near].mean())
        selected_plan = "A" if rate >= .95 and near_rate >= .9 else "B"
        projected = seconds / len(selected) * len(records)
        audit = dict(model_path=model.relative_to(ROOT).as_posix(), model_sha256=sha(model),
                     training=split, frames=len(selected), detections=int(hit.sum()), detection_rate=rate,
                     face_near_frames=int(near.sum()), face_near_detections=int(hit[near].sum()),
                     face_near_detection_rate=near_rate, estimation_thresholds=[.95,.90], seconds=seconds,
                     projected_v2_seconds=projected, chosen_plan=selected_plan,
                     mediapipe=mp.__version__, settings="CPU/IMAGE/face=1/confidence=.5")
        write_json(out/"face_pilot.json",audit)
        print(json.dumps(audit),flush=True)
        if projected > 7200:
            raise RuntimeError("STOP: projected face extraction exceeds two hours")
        if selected_plan == "B":
            return
        remaining = np.setdiff1d(np.arange(len(records)), selected)
        extra_seconds = detect(detector, remaining, records, points, valid)
    dest = ROOT / "data/processed/protocol_v1_face_landmarks_20261203"
    dest.mkdir(parents=True, exist_ok=False)
    with (dest/"face_xy.npz").open("xb") as stream:
        np.savez_compressed(stream,xy=points,usable=valid)
    write_json(dest/"metadata.json",dict(frames=len(records), points=478, pilot_seconds=seconds,
                additional_seconds=extra_seconds, model_sha256=sha(model),
                records_sha256=sha(root/"records.json"), array_sha256=sha(dest/"face_xy.npz")))
    print(f"Face bundle {len(records)} frames, {seconds+extra_seconds:.1f}s",flush=True)


if __name__ == "__main__":
    main()

"""Run a reproducible, image-mode landmark audit on immutable sampled frames."""

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import sys
import time
import urllib.request

import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.landmark_quality import pack_landmarks
from src.features.hand_crop import wrist_crop_box, restore_landmarks
from src.features.sequence_quality import validate_pool

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
              (11, 23), (12, 24), (23, 24), (0, 2), (0, 5), (2, 7), (5, 8)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_file(url, folder):
    target = folder / url.rsplit("/", 1)[-1]
    if not target.exists():
        print(f"Downloading {target.name}", flush=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read(40_000_001)
        if len(data) > 40_000_000:
            raise ValueError("Unexpected model size")
        with target.open("xb") as stream:
            stream.write(data)
    return target


def draw_points(image, packed, edges, colors):
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for slot in range(len(packed["detected"])):
        color = colors[slot % len(colors)]
        xy = packed["xyz"][slot, :, :2] * [width - 1, height - 1]
        mask = packed["usable"][slot]
        for a, b in edges:
            if mask[a] and mask[b]:
                draw.line([tuple(xy[a]), tuple(xy[b])], fill=color, width=2)
        for point, valid in zip(xy, mask):
            if valid:
                x, y = point
                draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)


def main():
    pipeline_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = Path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    protected = "protocol_path" in config
    if protected:
        if config.get("save_visualizations", True) or config.get("sequence_visualizations", True):
            raise ValueError("Protocol extraction requires all visualizations to be disabled")
        protocol_path = ROOT / config["protocol_path"]
        if digest(protocol_path) != config["protocol_sha256"]:
            raise ValueError("Frozen protocol checksum mismatch")
        protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
        if (config["manifest_glob"] != protocol["frame_manifest"]
                or config["output_dir"] != protocol["feature_dir"]
                or config["prior_output_dir"] != protocol["historical_features"]):
            raise ValueError("Feature paths differ from the frozen protocol")
        prior = json.loads((ROOT / config["prior_output_dir"] / "summary.json").read_text(encoding="utf-8"))
        settings = ("seed", "num_hands", "min_detection_confidence", "min_presence_confidence",
                    "hand_detection_confidence", "pose_visibility_threshold", "pose_presence_threshold",
                    "max_wrist_distance", "assignment_margin", "hand_crop", "hand_model_url", "pose_model_url")
        if any(config.get(k) != prior["config"].get(k) for k in settings):
            raise ValueError("Extraction or assignment settings differ from historical features")
        for label, model in prior["models"].items():
            path = ROOT / config["model_dir"] / model["url"].rsplit("/", 1)[-1]
            if not path.is_file() or digest(path) != model["sha256"]:
                raise ValueError(f"Historical {label} model file is missing or changed")
        if any(importlib.metadata.version(k) != v for k, v in prior["packages"].items()):
            raise ValueError("Installed extraction package versions differ from historical features")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    output, figures = ROOT / config["output_dir"], ROOT / config["figure_dir"]
    # Each run gets a fresh directory, preserving earlier research results.
    if output.exists() or figures.exists():
        raise FileExistsError("Choose fresh output/figure directories for a new run")
    manifests = sorted(ROOT.glob(config["manifest_glob"]))
    samples = [sample for path in manifests for sample in json.loads(path.read_text(encoding="utf-8"))]
    if not samples or len({s["path"] for s in samples}) != len(samples):
        raise ValueError("Missing samples or duplicate image paths")
    samples.sort(key=lambda s: (s["sequence"], s["frame_index"]))
    if "expected_frames" in config:
        validate_pool(samples, config)
    for sample in samples:
        if digest(ROOT / sample["path"]) != sample["sha256"]:
            raise ValueError("Raw image checksum mismatch")
    model_dir = ROOT / config["model_dir"]
    model_dir.mkdir(parents=True, exist_ok=True)
    hand_path = model_file(config["hand_model_url"], model_dir)
    pose_path = model_file(config["pose_model_url"], model_dir)
    vision = mp.tasks.vision
    base = mp.tasks.BaseOptions
    hand_options = vision.HandLandmarkerOptions(
        base_options=base(model_asset_path=str(hand_path), delegate=base.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, num_hands=config["num_hands"],
        min_hand_detection_confidence=config.get("hand_detection_confidence", config["min_detection_confidence"]),
        min_hand_presence_confidence=config["min_presence_confidence"])
    pose_options = vision.PoseLandmarkerOptions(
        base_options=base(model_asset_path=str(pose_path), delegate=base.Delegate.CPU),
        running_mode=vision.RunningMode.IMAGE, num_poses=1,
        min_pose_detection_confidence=config["min_detection_confidence"],
        min_pose_presence_confidence=config["min_presence_confidence"])
    output.mkdir(parents=True)
    if not protected:
        figures.mkdir(parents=True)
    started = time.perf_counter()
    arrays = defaultdict(list)
    records, tiles = [], defaultdict(list)
    save_visualizations = config.get("save_visualizations", True)
    initialization_started = time.perf_counter()
    with vision.HandLandmarker.create_from_options(hand_options) as hands, vision.PoseLandmarker.create_from_options(pose_options) as poses:
        initialization_seconds = time.perf_counter() - initialization_started
        for i, sample in enumerate(samples):
            frame_started = time.perf_counter()
            with Image.open(ROOT / sample["path"]) as source:
                if protected and (source.size != (256, 256) or source.mode != "RGB"):
                    raise ValueError("Expected 256x256 RGB protocol input")
                original = source.convert("RGB")
            pixels = np.asarray(original, dtype=np.uint8)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels)
            decode_seconds = time.perf_counter() - frame_started
            inference_started = time.perf_counter()
            pose_result = poses.detect(image)
            pose_seconds = time.perf_counter() - inference_started
            pose = pack_landmarks(pose_result.pose_landmarks, 1, 33,
                                  config["pose_visibility_threshold"], config["pose_presence_threshold"])
            crop_box, crop_status = (0, 0, *original.size), "full_image"
            if "hand_crop" in config:
                crop_box, crop_status = wrist_crop_box(pose, original.size, **config["hand_crop"])
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=np.asarray(original.crop(crop_box), dtype=np.uint8))
            inference_started = time.perf_counter()
            hand_result = hands.detect(image)
            hand_seconds = time.perf_counter() - inference_started
            groups = restore_landmarks(hand_result.hand_landmarks, crop_box, original.size)
            hand = pack_landmarks(groups, config["num_hands"], 21)
            for prefix, packed in (("hand", hand), ("pose", pose)):
                for key, value in packed.items():
                    arrays[f"{prefix}_{key}"].append(value)
            labels = [[{"label": c.category_name, "score": c.score} for c in group]
                      for group in hand_result.handedness]
            record = dict(sample, row=i, hands_detected=int(hand["detected"].sum()),
                          hand_crop_box=list(crop_box), hand_crop_status=crop_status,
                          pose_detected=bool(pose["detected"].any()), handedness=labels,
                          pose_usable_points=int(pose["usable"].sum()),
                          body_anchors_usable=bool(pose["usable"][0, [11, 12, 23, 24]].all()))
            records.append(record)
            if save_visualizations:
                overlay = original.copy()
                draw_points(overlay, pose, POSE_EDGES, ["cyan"])
                draw_points(overlay, hand, HAND_EDGES, ["yellow", "magenta"])
                overlay.save(figures / f"{i:03d}.png")
                tile = Image.new("RGB", (512, 286), "white")
                tile.paste(original, (0, 30))
                tile.paste(overlay, (256, 30))
                member = sample["member"]
                ImageDraw.Draw(tile).text((4, 7), f"{i:02d} {member}  hands={record['hands_detected']}", fill="black")
                tiles[member.split("/")[0]].append(tile)
            record["timing_ms"] = dict(decode_input=1000*decode_seconds,
                                       pose_inference=1000*pose_seconds,
                                       hand_inference=1000*hand_seconds,
                                       frame_total=1000*(time.perf_counter()-frame_started))
            if (i+1) % config.get("progress_every", 1) == 0 or i+1 == len(samples):
                progress = f"{i+1}/{len(samples)}"
                if not protected:
                    progress += f" hands={record['hands_detected']} pose={record['pose_detected']}"
                print(progress, flush=True)
    for signer, items in tiles.items():
        sheet = Image.new("RGB", (1536, ((len(items) + 2) // 3) * 286), "white")
        for index, tile in enumerate(items):
            sheet.paste(tile, ((index % 3) * 512, (index // 3) * 286))
        sheet.save(figures / f"{signer}.jpg", quality=95)
    packed_arrays = {key: np.stack(value) for key, value in arrays.items()}
    np.savez_compressed(output / "landmarks.npz", **packed_arrays)
    def counts(rows):
        return dict(frames=len(rows), hand_count_histogram=dict(Counter(r["hands_detected"] for r in rows)),
                    pose_detected=sum(r["pose_detected"] for r in rows),
                    body_anchors_usable=sum(r["body_anchors_usable"] for r in rows))
    if protected:
        grouped = {"by_role": {role: counts([r for r in records if r["member"].split("/")[0] in people])
                               for role, people in protocol["roles"].items()}}
    else:
        grouped = {"by_signer": {s: counts([r for r in records if r["member"].startswith(s + "/")])
                                 for s in sorted({r["member"].split("/")[0] for r in records})}}
    summary = dict(scope="Detection coverage only; no ground-truth recall or accuracy", overall=counts(records), **grouped,
                   runtime_seconds=time.perf_counter() - started, config=config,
                   timing=dict(model_initialization_seconds=initialization_seconds,
                               pipeline_seconds_before_final_source_check=time.perf_counter()-pipeline_started,
                               frame_ms={key:dict(total_ms=sum(r["timing_ms"][key] for r in records),
                                                  mean_ms=float(np.mean([r["timing_ms"][key] for r in records])),
                                                  p50_ms=float(np.percentile([r["timing_ms"][key] for r in records],50)),
                                                  p95_ms=float(np.percentile([r["timing_ms"][key] for r in records],95)))
                                         for key in records[0]["timing_ms"]}),
                   python=platform.python_version(), platform=platform.platform(),
                   packages={p: importlib.metadata.version(p) for p in ("mediapipe", "numpy", "Pillow", "PyYAML")},
                   models={"hand": {"url": config["hand_model_url"], "sha256": digest(hand_path)},
                           "pose": {"url": config["pose_model_url"], "sha256": digest(pose_path)}},
                   manifest_sha256={str(p.relative_to(ROOT)): digest(p) for p in manifests},
                   code_sha256={str(p.relative_to(ROOT)): digest(p) for p in
                                (Path(__file__), ROOT / "src/features/landmark_quality.py",
                                 ROOT / "src/features/hand_crop.py")},
                   arrays={k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in packed_arrays.items()})
    for sample in samples:
        if digest(ROOT / sample["path"]) != sample["sha256"]:
            raise ValueError("Raw image changed during extraction")
    if protected:
        # Retain the source-to-array mapping for the loader. Coverage and timing are published in aggregate.
        records = [dict(sample, row=i) for i, sample in enumerate(samples)]
    (output / "records.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "config.yaml").write_text(config_path.read_text(encoding="utf-8"), encoding="utf-8")
    if protected:
        (output / "extraction_runtime.json").write_text(json.dumps(
            {"seconds_through_source_check_and_output": time.perf_counter() - pipeline_started}), encoding="utf-8")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()

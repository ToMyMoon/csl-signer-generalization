"""Audit complete frame sequences using conservative pose-guided assignment."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.hand_assignment import assign_hands, longest_missing, validate_sequence
from scripts.extract_landmarks import HAND_EDGES, POSE_EDGES, draw_points


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if "protocol_path" in config:
        from scripts.protocol_landmark_quality import finish_protocol_features
        finish_protocol_features(ROOT, config)
        return
    base = ROOT / config["output_dir"]
    figures = ROOT / config["figure_dir"] / "sequence_review"
    visualize = config.get("sequence_visualizations", True)
    if any((base/name).exists() for name in ("assigned_hands.npz", "sequence_summary.json", "assignment_records.json")):
        raise FileExistsError("Sequence analysis outputs already exist; choose a fresh run")
    if visualize:
        figures.mkdir(exist_ok=False)
    records = json.loads((base / "records.json").read_text(encoding="utf-8"))
    arrays = np.load(base / "landmarks.npz")
    groups = defaultdict(list)
    for r in records:
        groups[r["sequence"]].append(r)
    n = len(records)
    assigned = np.full((n, 2, 21, 3), np.nan, np.float32)
    assignment = np.full((n, 2), -1, np.int64)
    mask = np.zeros((n, 2, 21), bool)
    diagnostics, summaries, tiles = [], [], []
    if visualize:
        timeline = Image.new("RGB", (1100, 90 * len(groups) + 40), "white")
        td = ImageDraw.Draw(timeline)
        td.text((10, 5), "Pose-defined L/R: green=matched; red=missing/rejected. Frame index, NOT time.", fill="black")
    for group_index, (sequence, rows) in enumerate(sorted(groups.items())):
        validate_sequence(rows)
        frames, statuses = [], []
        duplicate_labels = conflicts = 0
        for r in rows:
            i = r["row"]
            path = ROOT / r["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]:
                raise ValueError("Raw checksum mismatch")
            with Image.open(path) as source:
                original = source.convert("RGB")
            scale = np.array(original.size, dtype=float)
            ids, distances, status = assign_hands(
                arrays["hand_xyz"][i, :, 0, :2] * scale,
                arrays["hand_usable"][i, :, 0], arrays["pose_xyz"][i, 0, :, :2] * scale,
                arrays["pose_usable"][i, 0], config["max_wrist_distance"], config["assignment_margin"])
            assignment[i] = ids
            statuses.append(status)
            labels = [h[0]["label"] for h in r["handedness"]]
            duplicate_labels += len(labels) == 2 and len(set(labels)) < 2
            for side, detection in enumerate(ids):
                if detection >= 0:
                    assigned[i, side] = arrays["hand_xyz"][i, detection]
                    mask[i, side] = arrays["hand_usable"][i, detection]
                    conflicts += labels[detection] != ("Left", "Right")[side]
            diagnostics.append(dict(row=i, sequence=sequence, frame_index=r["frame_index"],
                                    side_to_detection=ids.tolist(), status=status,
                                    distances_shoulder_widths=[[float(v) if np.isfinite(v) else None for v in line] for line in distances]))
            if visualize:
                overlay = original.copy()
                pose = {k: arrays[f"pose_{k}"][i] for k in ("xyz", "detected", "usable")}
                hand = dict(xyz=assigned[i], detected=ids >= 0, usable=mask[i])
                draw_points(overlay, pose, POSE_EDGES, ["cyan"])
                draw_points(overlay, hand, HAND_EDGES, ["lime", "red"])
                tile = Image.new("RGB", (512, 286), "white")
                tile.paste(original, (0, 30))
                tile.paste(overlay, (256, 30))
                ImageDraw.Draw(tile).text((3, 8), f"{sequence.replace(chr(92), '/')} f={r['frame_index']+1} {status}", fill="black")
                frames.append(tile)
        if visualize:
            name = sequence.replace("\\", "_").replace("/", "_")
            # Fixed display duration is deliberately unrelated to unknown capture fps.
            frames[0].save(figures / f"{name}.gif", save_all=True, append_images=frames[1:], duration=200, loop=0)
            representative = sorted(set([len(frames)//4, len(frames)//2, 3*len(frames)//4]))
            strip = Image.new("RGB", (1536, 286), "white")
            for col, index in enumerate(representative):
                strip.paste(frames[index], (col*512, 0))
            tiles.append(strip)
        indices = [r["row"] for r in rows]
        accepted = assignment[indices] >= 0
        jumps = []
        for side in range(2):
            values = []
            for a, b in zip(indices[:-1], indices[1:]):
                if assignment[a, side] >= 0 and assignment[b, side] >= 0:
                    values.append(float(np.linalg.norm(assigned[b, side, 0, :2] - assigned[a, side, 0, :2])))
            jumps.append(max(values) if values else None)
        summaries.append(dict(sequence=sequence, frames=len(rows),
                              raw_hands=dict(Counter(r["hands_detected"] for r in rows)),
                              pose_frames=sum(r["pose_detected"] for r in rows),
                              duplicate_handedness_frames=int(duplicate_labels),
                              assigned_left=int(accepted[:, 0].sum()), assigned_right=int(accepted[:, 1].sum()),
                              both_assigned=int(accepted.all(axis=1).sum()),
                              statuses=dict(Counter(statuses)),
                              longest_missing_left=longest_missing(accepted[:, 0]),
                              longest_missing_right=longest_missing(accepted[:, 1]),
                              handedness_disagreements=int(conflicts),
                              max_adjacent_wrist_displacement_image_units=jumps))
        if visualize:
            y = 40 + group_index*90
            td.text((10, y), sequence.replace("\\", "/"), fill="black")
            for side in range(2):
                td.text((10, y+22+side*22), ("L", "R")[side], fill="black")
                for j, value in enumerate(accepted[:, side]):
                    x = 50+j*30
                    td.rectangle((x, y+22+side*22, x+27, y+39+side*22), fill="seagreen" if value else "firebrick")
    if visualize:
        for page in range((len(tiles)+2)//3):
            sheet = Image.new("RGB", (1536, 858), "white")
            for j, tile in enumerate(tiles[page*3:page*3+3]):
                sheet.paste(tile, (0, j*286))
            sheet.save(figures / f"review_{page+1}.jpg", quality=95)
        timeline.save(figures / "missing_timeline.png")
    np.savez_compressed(base / "assigned_hands.npz", xyz=assigned, usable=mask, side_to_detection=assignment)
    summary = dict(frames=n, sequences=len(groups), raw_hand_count_histogram=dict(Counter(r["hands_detected"] for r in records)),
                   pose_frames=sum(r["pose_detected"] for r in records),
                   assigned_left=int((assignment[:,0]>=0).sum()), assigned_right=int((assignment[:,1]>=0).sum()),
                   both_assigned=int((assignment>=0).all(axis=1).sum()),
                   statuses=dict(Counter(d["status"] for d in diagnostics)),
                   duplicate_handedness_frames=sum(s["duplicate_handedness_frames"] for s in summaries),
                   handedness_disagreements=sum(s["handedness_disagreements"] for s in summaries),
                   per_sequence=summaries, scope="Geometric consistency diagnostics, not accuracy; no interpolation")
    (base / "sequence_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (base / "assignment_records.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k!="per_sequence"}, indent=2))


if __name__ == "__main__":
    main()

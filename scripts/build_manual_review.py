"""Build an offline review packet, leaving all human answers unset."""
import argparse
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.extract_landmarks import draw_points, HAND_EDGES


def spaced(rows, count):
    if count < 1 or not rows:
        return []
    return [rows[i] for i in sorted(set(np.linspace(0, len(rows)-1, min(count, len(rows)), dtype=int)))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/manual_review.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    source = ROOT / config["source_dir"]
    records = json.loads((source / "records.json").read_text(encoding="utf-8"))
    diagnostics = {d["row"]: d for d in json.loads((source / "assignment_records.json").read_text())}
    arrays = np.load(source / "landmarks.npz")
    selected = {}
    for r in records:
        if diagnostics[r["row"]]["status"] == "ambiguous":
            selected[r["row"]] = "ambiguous"
        elif r["hands_detected"] == 0:
            selected[r["row"]] = "zero_hand"
    signers = sorted({r["member"].split("/")[0] for r in records})
    for signer in signers:
        for kind, count in (("single_hand", config["single_hand_per_signer"]), ("control", config["control_per_signer"])):
            pool = [r for r in records if r["member"].startswith(signer + "/") and r["row"] not in selected
                    and r["hands_detected"] == (1 if kind == "single_hand" else 2)
                    and (kind != "control" or all(i >= 0 for i in diagnostics[r["row"]]["side_to_detection"]))]
            for r in spaced(pool, count):
                selected[r["row"]] = kind
    order = {name: i for i, name in enumerate(("ambiguous", "zero_hand", "single_hand", "control"))}
    images, cases = {}, []
    by_frame = {(r["sequence"], r["frame_index"]): r for r in records}

    def original(record):
        key = str(record["row"])
        if key not in images:
            data = (ROOT / record["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != record["sha256"]:
                raise ValueError("Source checksum mismatch")
            images[key] = "data:image/jpeg;base64," + base64.b64encode(data).decode()
        return key

    for row in sorted(selected, key=lambda i: (order[selected[i]], i)):
        r = records[row]
        key = original(r)
        with Image.open(ROOT / r["path"]) as image:
            overlay = image.convert("RGB")
        packed = {k: arrays[f"hand_{k}"][row] for k in ("xyz", "detected", "usable")}
        draw_points(overlay, packed, HAND_EDGES, ["yellow", "magenta"])
        draw = ImageDraw.Draw(overlay)
        for index in range(r["hands_detected"]):
            x, y = arrays["hand_xyz"][row, index, 0, :2] * [255, 255]
            x, y = min(239, max(0, x)), min(239, max(0, y-15))
            draw.rectangle((x, y, x+15, y+15), fill="black")
            draw.text((x+3, y+1), "AB"[index], fill=("yellow", "magenta")[index])
        buffer = io.BytesIO()
        overlay.save(buffer, format="PNG")
        images[key + "_overlay"] = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
        neighbors = []
        for delta in (-1, 1):
            neighbor = by_frame.get((r["sequence"], r["frame_index"]+delta))
            neighbors.append(None if neighbor is None else {"image": original(neighbor), "frame": neighbor["frame_index"]+1})
        cases.append(dict(id=f"row_{row:03d}", row=row, member=r["member"], source_sha256=r["sha256"],
                          reason=selected[row], frame=r["frame_index"]+1, total_frames=r["sequence_frames"],
                          hands=r["hands_detected"], image=key, overlay=key+"_overlay", neighbors=neighbors))
    manifest = dict(schema_version=1, source_run=source.name, config=config, cases=cases)
    packet_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    payload = dict(manifest, packet_id=packet_id, images=images)
    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=False)
    template = (ROOT / "scripts/manual_review_template.html").read_text(encoding="utf-8")
    (output / "review.html").write_text(template.replace("__REVIEW_DATA__", json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    (output / "selection.json").write_text(json.dumps(dict(manifest, packet_id=packet_id), ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(dict(cases=len(cases), selection=dict(Counter(selected.values())), output=str(output)), ensure_ascii=False))


if __name__ == "__main__":
    main()

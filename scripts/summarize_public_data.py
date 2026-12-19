"""Check downloaded audit samples and archive inventories; produce a contact sheet."""

import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import zipfile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]


def main():
    audit = ROOT / "data/processed/nationalcsl_dp_audit"
    raw = ROOT / "data/raw/nationalcsl_dp_v3"
    with (raw / "53281958_gloss.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    labels = {r[0]: r[1] for r in rows[1:]}
    if len(labels) != len(rows) - 1:
        raise ValueError("Duplicate class IDs")
    result = {"scope": "Initial audit, not a training or evaluation result",
              "labels": len(labels), "csv_row_widths": dict(Counter(map(len, rows))),
              "archives": [], "samples": []}
    coverages = []
    for inventory in sorted(audit.glob("*_members.csv")):
        groups = defaultdict(list)
        with inventory.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                path = Path(row["member"])
                if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                    groups[str(path.parent)].append(int(path.stem))
        if not groups:
            continue
        views = defaultdict(set)
        noncontiguous = []
        for name, frames in groups.items():
            parts = Path(name).parts
            signer, view, class_id = parts[-3:]
            if class_id not in labels:
                raise ValueError(f"Unknown class: {class_id}")
            views[view].add(class_id)
            if sorted(frames) != list(range(1, len(frames) + 1)):
                noncontiguous.append(name)
        counts = [len(v) for v in groups.values()]
        result["archives"].append({"file_id": inventory.stem.split("_")[0], "signer": signer,
                                   "views": {k: len(v) for k, v in views.items()},
                                   "sequences": len(groups), "frames": sum(counts),
                                   "frames_min": min(counts), "frames_median": statistics.median(counts),
                                   "frames_max": max(counts), "noncontiguous": noncontiguous})
        coverages.extend(views.values())
    result["common_classes_all_inspected_views"] = len(set.intersection(*coverages)) if coverages else 0
    # Samples are spread over time but currently cover only the first three class IDs.
    groups = defaultdict(list)
    for manifest in sorted(audit.glob("*_samples.json")):
        for sample in json.loads(manifest.read_text()):
            path = ROOT / sample["path"]
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != sample["sha256"]:
                raise ValueError(f"Changed raw sample: {path}")
            if f"{zipfile.crc32(data):08x}" != sample["crc32"]:
                raise ValueError(f"CRC mismatch: {path}")
            with Image.open(path) as image:
                image.load()
                sample["size"] = list(image.size)
                sample["mode"] = image.mode
            result["samples"].append(sample)
            groups[sample["sequence"]].append(sample)
    sheet = Image.new("RGB", (5 * 256, max(1, len(groups)) * 290), "white")
    draw = ImageDraw.Draw(sheet)
    for row_index, (sequence, samples) in enumerate(sorted(groups.items())):
        draw.text((6, row_index * 290 + 5), sequence.replace("\\", "/"), fill="black")
        for col, sample in enumerate(sorted(samples, key=lambda x: x["frame_index"])):
            with Image.open(ROOT / sample["path"]) as frame:
                sheet.paste(frame.convert("RGB"), (col * 256, row_index * 290 + 30))
    destination = ROOT / "outputs/figures/nationalcsl_dp_contact_sheet.jpg"
    sheet.save(destination, quality=92)
    (audit / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}, ensure_ascii=False, indent=2))
    print(f"Decoded and checksum-verified {len(result['samples'])} sampled images; contact sheet: {destination}")


if __name__ == "__main__":
    main()

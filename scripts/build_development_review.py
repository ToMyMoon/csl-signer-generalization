"""Verify a development-only import and make original-frame review sheets.

No anatomical labels, model accuracy or evaluation split are inferred here.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import html
import io
import json
import os
from pathlib import Path
import sys
import zipfile

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.inspect_public_data import new_file


def csv_bytes(fieldnames, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--animate", action="store_true",
                        help="Also show all imported frames as fixed-speed inspection GIFs")
    args = parser.parse_args()
    audit, output = (ROOT / args.audit_dir).resolve(), (ROOT / args.output_dir).resolve()
    if not audit.is_relative_to((ROOT / "data/processed").resolve()):
        raise ValueError("Audit must be under data/processed")
    if not output.is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("Review output must be under outputs")
    with (ROOT / "data/raw/nationalcsl_dp_v3/53281958_gloss.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.reader(stream))[1:]
    labels = {row[0]: row[1] for row in rows}
    if len(labels) != len(rows):
        raise ValueError("Duplicate label IDs")
    manifests = sorted(audit.glob("*_samples.json"))
    records = [r for path in manifests for r in json.loads(path.read_text(encoding="utf-8"))]
    if not records or len({r["path"] for r in records}) != len(records):
        raise ValueError("Empty or duplicate source images")
    groups = defaultdict(list)
    for record in records:
        sequence = record["sequence"].replace("\\", "/")
        parts = sequence.split("/")
        if len(parts) != 3 or parts[1] != "front" or parts[2] not in labels:
            raise ValueError(f"Invalid front-view sequence or class: {sequence}")
        member = record["member"].replace("\\", "/")
        if str(Path(member).parent).replace("\\", "/") != sequence:
            raise ValueError("Source member and sequence disagree")
        path = (ROOT / record["path"]).resolve()
        if not path.is_relative_to(audit / "source_frames"):
            raise ValueError("Imported image is outside this audit source-copy directory")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"SHA-256 mismatch: {path}")
        if f"{zipfile.crc32(data):08x}" != record["crc32"]:
            raise ValueError(f"CRC mismatch: {path}")
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.size != (256, 256) or image.mode != "RGB":
                raise ValueError(f"Unexpected image shape or mode: {path}")
        groups[sequence].append(record)
    selections = [json.loads(p.read_text(encoding="utf-8"))
                  for p in sorted(audit.glob("*_selection.json"))]
    if {s for selection in selections for s in selection["selected_sequences"]} != {
        r["sequence"] for r in records
    }:
        raise ValueError("Not all selected sequences have a completed source manifest")
    sequence_rows, by_class, signer_classes = [], defaultdict(list), defaultdict(set)
    for sequence, samples in sorted(groups.items()):
        signer, view, class_id = sequence.split("/")
        samples.sort(key=lambda r: r["frame_index"])
        count = samples[0]["sequence_frames"]
        indices = [r["frame_index"] for r in samples]
        if len(set(indices)) != len(indices) or any(
            r["sequence_frames"] != count or not 0 <= r["frame_index"] < count for r in samples
        ):
            raise ValueError(f"Invalid source-frame indices: {sequence}")
        by_class[class_id].append((signer, samples))
        signer_classes[signer].add(class_id)
        sequence_rows.append({"sample_id":sequence, "signer_id":signer, "view":view,
                              "class_id":class_id, "label":labels[class_id],
                              "source_frame_count":count, "imported_frames":len(samples),
                              "complete_sequence_imported":len(samples) == count,
                              "role":"development_review_only"})
    if len({frozenset(classes) for classes in signer_classes.values()}) != 1:
        raise ValueError("Candidate classes differ across development signers")
    review_rows, sections = [], []
    for class_id, sequences in sorted(by_class.items()):
        # Original-frame montage only; timings are source indices, not real seconds.
        columns = min(5, max(len(samples) for _, samples in sequences))
        sheet = Image.new("RGB", (columns * 160, len(sequences) * 200), "white")
        draw = ImageDraw.Draw(sheet)
        animations = []
        for row, (signer, samples) in enumerate(sequences):
            draw.text((5, row * 200 + 3), f"{class_id} / {signer}", fill="black")
            # Displaying five frames does not change full source validation above.
            positions = sorted({round(i * (len(samples) - 1) / 4) for i in range(5)})
            for col, position in enumerate(positions):
                record = samples[position]
                with Image.open(ROOT / record["path"]) as image:
                    sheet.paste(image.resize((160,160)), (col*160, row*200+20))
                draw.text((col*160+4, row*200+182),
                          f"index {record['frame_index']}/{record['sequence_frames']-1}", fill="black")
            if args.animate:
                frames = []
                for record in samples:
                    with Image.open(ROOT / record["path"]) as image:
                        frames.append(image.convert("RGB"))
                buffer = io.BytesIO()
                frames[0].save(buffer,format="GIF",save_all=True,append_images=frames[1:],
                               duration=200,loop=0,disposal=2)
                name = f"{class_id}-{signer}.gif"
                new_file(output / "figures" / name, buffer.getvalue())
                animations.append(f'<figure><figcaption>{html.escape(signer)}</figcaption>'
                                  f'<img loading="lazy" src="figures/{name}" alt="{class_id} {signer}"></figure>')
        buffer = io.BytesIO()
        sheet.save(buffer, format="PNG")
        new_file(output / "figures" / f"class-{class_id}.png", buffer.getvalue())
        review_rows.append({"class_id":class_id, "label":labels[class_id],
                            "development_signers":len(sequences), "spatial_regions":"",
                            "hand_usage":"", "motion":"", "quality_notes":"",
                            "confusable_class_ids":"", "decision":"pending_visual_review",
                            "annotation_source":"", "notes":""})
        sections.append(f'<section><h2>{class_id} {html.escape(labels[class_id])}</h2>'
                        f'<img loading="lazy" src="figures/class-{class_id}.png" '
                        f'alt="{class_id} original development frames">'
                        '<p>位置、单双手与动作质量尚未标注；五帧概览不能代替完整序列。</p>'
                        + ''.join(animations) + '</section>')
    summary = {"scope":"Development-only candidate review, not a training or evaluation split",
               "signers":sorted(signer_classes), "classes":sorted(by_class),
               "sequences":len(groups), "images":len(records),
               "source_frames_in_selected_sequences":sum(r["source_frame_count"] for r in sequence_rows),
               "decoded_shape":[256,256,3], "all_sha256_crc_and_decode_checks_passed":True,
               "spatial_coverage_status":"pending_visual_review",
               "final_signer_split_status":"not_created", "source_manifests":{},
               "all_frames_imported":all(r["complete_sequence_imported"] for r in sequence_rows)}
    if args.animate:
        summary["inspection_animation_duration_ms"] = 200
        summary["animation_is_recording_speed"] = False
    for path in manifests:
        summary["source_manifests"][os.path.relpath(path, ROOT)] = hashlib.sha256(path.read_bytes()).hexdigest()
    new_file(output / "sequence_inventory.csv", csv_bytes(list(sequence_rows[0]), sequence_rows))
    new_file(output / "candidate_review.csv", csv_bytes(list(review_rows[0]), review_rows))
    new_file(output / "summary.json", json.dumps(summary,ensure_ascii=False,indent=2).encode("utf-8"))
    document = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>开发候选词原图审核</title><style>'
                'body{font:16px system-ui;max-width:1000px;margin:32px auto;padding:0 20px;color:#202830}'
                'section{margin:32px 0;border-top:1px solid #ddd}img{max-width:100%;height:auto}'
                'figure{display:inline-block;margin:10px}figure img{width:256px}'
                '</style><h1>开发候选词原图审核</h1>'
                '<p>只含 Participant_01–03 开发人员。每行同一人，每列为该序列均匀抽取的位置，'
                '不是同步时间或每秒采样。实际身体位置须看图／完整动作确认，不能从词义推断。</p>'
                '<p>请在同目录 candidate_review.csv 记录观察和来源；所有人工判断初始为空。</p>'
                '<p>若有动画，固定每帧 200 ms，仅供检查，不是原录制速度，三位人员也没有时间同步。</p>'
                + ''.join(sections) + '</html>')
    new_file(output / "review.html", document.encode("utf-8"))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()

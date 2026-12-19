"""Validate a frozen development download and publish a new combined manifest."""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.inspect_public_data import new_file


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-file",required=True)
    parser.add_argument("--prior-manifest",required=True)
    parser.add_argument("--pool-dir",required=True)
    args = parser.parse_args()
    selection_path = Path(args.selection_file)
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    audit = (ROOT/selection["download"]["audit_dir"]).resolve()
    output = (ROOT/selection["download"]["output_dir"]).resolve()
    pool = (ROOT/args.pool_dir).resolve()
    if not audit.is_relative_to((ROOT/"data/processed").resolve()) or not pool.is_relative_to((ROOT/"data/processed").resolve()):
        raise ValueError("Data outputs must stay under data/processed")
    if not output.is_relative_to((ROOT/"outputs").resolve()):
        raise ValueError("Report output must stay under outputs")
    expected_classes = set(selection["selected_class_ids"])
    expected_files = set(selection["download_file_ids"])
    manifests = [audit/f"{file_id}_samples.json" for file_id in selection["download_file_ids"]]
    new_rows = [r for path in manifests for r in json.loads(path.read_text(encoding="utf-8"))]
    if len(new_rows) != selection["estimated_development_frames"]:
        raise ValueError("Imported frame count differs from the frozen directory plan")
    if {r["file_id"] for r in new_rows} != expected_files:
        raise ValueError("Unexpected download participant/file ID")
    for row in new_rows:
        path = (ROOT/row["path"]).resolve()
        if not path.is_relative_to(audit/"source_frames"):
            raise ValueError("New frame is outside the declared import directory")
    prior_path = ROOT/args.prior_manifest
    old_rows = json.loads(prior_path.read_text(encoding="utf-8"))
    all_rows = old_rows+new_rows
    if len({r["member"] for r in all_rows}) != len(all_rows):
        raise ValueError("Source member duplicated between old and new batches")
    groups, new_groups, hashes = defaultdict(list),defaultdict(list),defaultdict(list)
    new_members = {r["member"] for r in new_rows}
    classes, signers = set(),set()
    for row in all_rows:
        sequence = row["sequence"].replace("\\","/")
        signer, view, class_id = sequence.split("/")
        if view != "front" or signer not in selection["development_signers"]:
            raise ValueError("Combined pool contains non-development personnel or another view")
        if row["member"] in new_members and class_id not in expected_classes:
            raise ValueError("New class is outside the frozen class plan")
        member_sequence = str(Path(row["member"]).parent).replace("\\","/")
        if member_sequence != sequence:
            raise ValueError("Frame source member and sequence disagree")
        path = (ROOT/row["path"]).resolve()
        if not path.is_relative_to((ROOT/"data").resolve()):
            raise ValueError("Source frame path escapes data")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"] or f"{zipfile.crc32(data):08x}" != row["crc32"]:
            raise ValueError(f"Source frame checksum failed: {row['member']}")
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.size != (256,256) or image.mode != "RGB":
                raise ValueError("Unexpected decoded image shape/type")
        groups[sequence].append(row)
        if row["member"] in new_members:
            new_groups[sequence].append(row)
        hashes[row["sha256"]].append(row["member"])
        classes.add(class_id)
        signers.add(signer)
    for sequence, rows in groups.items():
        size = rows[0]["sequence_frames"]
        if any(r["sequence_frames"] != size for r in rows) or sorted(r["frame_index"] for r in rows) != list(range(size)):
            raise ValueError(f"Incomplete or duplicated frame indices: {sequence}")
    expected_sequences = {f"{s}/front/{c}" for s in selection["development_signers"] for c in expected_classes}
    if set(new_groups) != expected_sequences:
        raise ValueError("Selected class/participant combinations are incomplete")
    if classes != expected_classes | set(selection["excluded_prior_class_ids"]):
        raise ValueError("Combined vocabulary differs from old plus selected classes")
    all_rows.sort(key=lambda r:(r["sequence"].replace("\\","/"),r["frame_index"]))
    inventory = [{"sample_id":sequence,"signer_id":sequence.split('/')[0],
                  "view":"front","class_id":sequence.split('/')[-1],
                  "frames":len(rows),"role":"development_only"} for sequence,rows in sorted(groups.items())]
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream,fieldnames=list(inventory[0]))
    writer.writeheader();writer.writerows(inventory)
    result = {"version":pool.name,"scope":"Development candidate pool, not a frozen benchmark or SI result",
              "signers":sorted(signers),"class_ids":sorted(classes),
              "sequences":len(groups),"unique_source_frames":len(all_rows),
              "prior_source_frames":len(old_rows),"new_source_frames":len(new_rows),
              "new_classes":len(expected_classes),"new_sequences":len(new_groups),
              "selection_sha256":digest(selection_path),"prior_manifest_sha256":digest(prior_path),
              "new_source_manifests_sha256":{str(p.relative_to(ROOT)):digest(p) for p in manifests},
              "checksums_decode_shape_and_sequence_indices_verified":True,
              "source_image_shapes":[256,256,3],"original_recording_intervals":"unknown",
              "spatial_coverage":"not_yet_estimated","formal_split":"not_created",
              "duplicate_image_hash_groups":[members for members in hashes.values() if len(members)>1],
              "nondevelopment_images_downloaded":False,"recognition_training_run":False}
    new_file(pool/"frames.json",json.dumps(all_rows,ensure_ascii=False,indent=2).encode("utf-8"))
    new_file(pool/"sequence_inventory.csv",stream.getvalue().encode("utf-8-sig"))
    new_file(pool/"dataset_record.json",json.dumps(result,ensure_ascii=False,indent=2).encode("utf-8"))
    new_file(output/"verification.json",json.dumps(result,ensure_ascii=False,indent=2).encode("utf-8"))
    print(json.dumps({k:result[k] for k in ["class_ids","sequences","unique_source_frames","new_classes","new_sequences","new_source_frames","checksums_decode_shape_and_sequence_indices_verified"]}))


if __name__ == "__main__":
    main()

"""Validate the local front-frame imports against the frozen plan and publish one manifest."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import sys
import tempfile
import zlib

from PIL import Image
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.protocol import digest, role_for
from src.features.hand_assignment import validate_sequence


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def publish_json(path, value):
    """Publish only complete files and preserve any earlier run at this destination."""
    payload = json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Different existing result: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    staging = Path(temporary.name)
    try:
        with temporary:
            temporary.write(payload)
        if os.name == "nt":
            # On Windows rename is atomic here and fails if the target already exists.
            staging.rename(path)
        else:
            os.link(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def verify_archive(rows, inventory_path, person, file_id, expected_lengths, root, allowed_dir):
    """Map every selected frame to its pinned ZIP member and local decoded bytes."""
    groups = defaultdict(list)
    member_rows = {}
    local_paths = set()
    for row in rows:
        member = PurePosixPath(row["member"].replace("\\", "/"))
        sequence = row["sequence"].replace("\\", "/")
        if (len(member.parts) != 4 or member.parts[:2] != (person, "front")
                or row["file_id"] != file_id or str(member.parent) != sequence
                or sequence not in expected_lengths or member.suffix.lower() not in (".jpg", ".jpeg", ".png")
                or not member.stem.isascii() or not member.stem.isdecimal()
                or int(member.stem) != row["frame_index"] + 1
                or row["sequence_frames"] != expected_lengths[sequence]):
            raise ValueError("Frame identity, view or number differs from frozen inventory")
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(allowed_dir) or path in local_paths or str(member) in member_rows:
            raise ValueError("Unexpected frame path or duplicate source frame")
        local_paths.add(path)
        member_rows[str(member)] = (row, path)
        groups[sequence].append(row)
    if groups.keys() != expected_lengths.keys():
        raise ValueError("Selected sequences do not cover the frozen participant vocabulary")
    for frames in groups.values():
        validate_sequence(sorted(frames, key=lambda frame: frame["frame_index"]))

    total_bytes = 0
    with inventory_path.open(encoding="utf-8-sig", newline="") as stream:
        for entry in csv.DictReader(stream):
            record = member_rows.pop(entry["member"].replace("\\", "/"), None)
            if record is None:
                continue
            row, path = record
            data = path.read_bytes()
            if (len(data) != int(entry["size"]) or row["crc32"] != entry["crc32"]
                    or f"{zlib.crc32(data):08x}" != row["crc32"]
                    or hashlib.sha256(data).hexdigest() != row["sha256"]):
                raise ValueError("Frame bytes or checksum differ from manifest or pinned source inventory")
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                if image.size != (256, 256) or image.mode != "RGB":
                    raise ValueError("Source does not decode as 256 x 256 RGB")
            total_bytes += len(data)
    if member_rows:
        raise ValueError("Source members missing from pinned inventory")
    return total_bytes


def finalize(protocol_path, import_dir, report_dir, replacements=None):
    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    plan = read_json(ROOT / protocol["plan_dir"] / "download_plan.json")
    protocol_hash = digest(protocol_path)
    if protocol_hash != plan["protocol_sha256"]:
        raise ValueError("Protocol differs from frozen plan")
    frame_dir = (ROOT / protocol["frame_dir"]).resolve()
    if not import_dir.is_relative_to(frame_dir) or not report_dir.is_relative_to((ROOT / "outputs").resolve()):
        raise ValueError("Import or report path outside protocol directories")
    replacements = replacements or {}
    if not replacements.keys() <= {item["file_id"] for item in plan["downloads"]} or any(
            not path.is_relative_to(frame_dir) for path in replacements.values()):
        raise ValueError("Replacement audit must belong to a planned archive and stay under the frame directory")
    role_counts = defaultdict(Counter)
    vocab = protocol["vocabularies"]["V2"]
    with (ROOT / vocab["path"]).open(encoding="utf-8-sig", newline="") as stream:
        vocabulary = list(csv.DictReader(stream))
    if [row["class_id"] for row in vocabulary] != sorted(plan["v2_class_ids"]):
        raise ValueError("V2 vocabulary differs from frozen plan")
    historical = read_json(ROOT / protocol["historical_frame_manifest"])
    history_by_id = defaultdict(list)
    for row in historical:
        history_by_id[row["file_id"]].append(row)
    if set(history_by_id) != {protocol["archives"][p]["file_id"] for p in protocol["identity_policy"]["previously_viewed_signers"]}:
        raise ValueError("Unexpected historical archive IDs")
    if [i["participant"] for i in plan["downloads"]] != list(protocol["archives"]):
        raise ValueError("Download plan participants differ from frozen protocol")

    all_rows = list(historical)
    transfers = Counter()
    verified_new_bytes = 0
    new_sequences = 0
    metadata_hash = digest(ROOT / protocol["source_metadata"])
    for item in plan["downloads"]:
        person, file_id = item["participant"], item["file_id"]
        archive = protocol["archives"][person]
        selection = read_json(ROOT / item["selection_file"])
        inventory_path = ROOT / archive["inventory"]
        if (archive["file_id"] != file_id or selection["download_file_ids"] != [file_id]
                or selection["protocol_sha256"] != protocol_hash or selection["metadata_sha256"] != metadata_hash
                or selection["inventory_sha256_by_file_id"][str(file_id)] != digest(inventory_path)):
            raise ValueError("Archive provenance differs from frozen selection")
        audit_dir = replacements.get(file_id, import_dir)
        if file_id in replacements:
            previous = read_json(import_dir / f"{file_id}_transfer.json")
            if previous["completed"] or previous["file_id"] != file_id:
                raise ValueError("Replacement records require a matching incomplete original archive")
        transfer = read_json(audit_dir / f"{file_id}_transfer.json")
        rows = read_json(audit_dir / f"{file_id}_samples.json")
        if file_id in replacements and transfer.get("prior_requested_bytes", 0) < (
                previous["requested_bytes"] + previous.get("prior_requested_bytes", 0)):
            raise ValueError("Replacement did not carry forward its earlier range budget")
        if (transfer["completed"] is not True or transfer["file_id"] != file_id
                or len(rows) != transfer["frames_verified"] or len(rows) != item["expected_frames"]
                or transfer["requested_bytes"] + transfer.get("prior_requested_bytes", 0) > selection["remote_max_bytes"]):
            raise ValueError("Missing or inconsistent completed transfer")
        new_classes = set(selection["selected_class_ids"])
        lengths = {f"{person}/front/{r['class_id']}": int(r[f"{person}_frames"]) for r in vocabulary}
        incoming = {s: n for s, n in lengths.items() if s.rsplit("/", 1)[1] in new_classes}
        prior = {s: n for s, n in lengths.items() if s not in incoming}
        if prior:
            verify_archive(history_by_id[file_id], inventory_path, person, file_id, prior, ROOT, ROOT / "data")
        elif history_by_id.get(file_id):
            raise ValueError("Historical frames overlap the new selection")
        actual_bytes = verify_archive(rows, inventory_path, person, file_id, incoming, ROOT,
                                      import_dir / "source_frames" / str(file_id))
        if actual_bytes != transfer["image_bytes_verified"] or actual_bytes != item["expected_image_bytes"]:
            raise ValueError("Verified payload differs from frozen plan or transfer record")
        for field in ("transferred_bytes", "requested_bytes", "request_count", "failed_attempts", "retries"):
            transfers[field] += transfer[field]
        transfers["prior_requested_bytes"] += transfer.get("prior_requested_bytes", 0)
        actual_role = role_counts[role_for(person, protocol)]
        actual_role.update(sequences=len(lengths), frames=len(rows) + len(history_by_id[file_id]))
        new_sequences += len(incoming)
        verified_new_bytes += actual_bytes
        all_rows.extend(rows)
    if (len(all_rows) != plan["total_frames"] or len(all_rows) - len(historical) != plan["new_frames"]
            or new_sequences != plan["new_sequences"] or verified_new_bytes != plan["new_image_bytes"]
            or transfers["requested_bytes"] + transfers["prior_requested_bytes"] > plan["maximum_wire_requested_bytes"]):
        raise ValueError("Final totals differ from frozen plan or exceed request budget")
    if len({r["path"] for r in all_rows}) != len(all_rows):
        raise ValueError("Combined frame paths must be unique")
    all_rows.sort(key=lambda r: (r["sequence"].replace("\\", "/"), r["frame_index"]))
    counts = Counter(r["sha256"] for r in all_rows)
    summary = dict(protocol_sha256=protocol_hash, source_metadata_sha256=metadata_hash,
                   historical_frames=len(historical), new_sequences=new_sequences,
                   new_frames=len(all_rows)-len(historical), verified_new_image_bytes=verified_new_bytes,
                   total_frames=len(all_rows), by_role=role_counts, transfer_totals=transfers,
                   repeated_image_hash_groups=sum(n > 1 for n in counts.values()))
    publish_json(report_dir / "frames_verified.json", summary)
    publish_json(ROOT / protocol["frame_manifest"], all_rows)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/protocol_v1.yaml")
    parser.add_argument("--import-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--replacement-audit", action="append", nargs=2, metavar=("FILE_ID", "DIRECTORY"),
                        help="New records for a previously incomplete archive, with frames in the original frame store")
    args = parser.parse_args()
    replacements = {int(file_id): Path(path).resolve() for file_id, path in args.replacement_audit or []}
    finalize(args.protocol.resolve(), args.import_dir.resolve(), args.report_dir.resolve(), replacements)

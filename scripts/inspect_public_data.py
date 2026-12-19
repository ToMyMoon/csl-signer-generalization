"""Inspect pinned NationalCSL-DP archives without downloading whole ZIPs.

Outputs are an audit only, never an official train/validation/test split.
Source downloads are created exclusively and are never overwritten.
"""

import argparse
import atexit
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.remote_zip import HTTPRangeFile


def new_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to overwrite: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(content)


def fetch_small(url, limit=2_000_000):
    with urllib.request.urlopen(url, timeout=45) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Small download limit exceeded")
    return data


def select_sequences(sequences, count, class_ids=None):
    """Explicit class selection stays in the front view; no silent view fallback."""
    fronts = sorted(k for k in sequences if "/front/" in k.replace("\\", "/").lower())
    if class_ids is None:
        return (fronts or sorted(sequences))[:count]
    if count:
        raise ValueError("Use either --class-id or --samples, not both")
    if len(set(class_ids)) != len(class_ids) or any(
        not re.fullmatch(r"[0-9]{4}", value) for value in class_ids
    ):
        raise ValueError("Class IDs must be unique four-digit strings, preserving leading zeroes")
    selected = [k for k in fronts if k.replace("\\", "/").rsplit("/", 1)[-1] in class_ids]
    found = {k.replace("\\", "/").rsplit("/", 1)[-1] for k in selected}
    missing = set(class_ids) - found
    if missing:
        raise ValueError(f"Requested classes have no front sequence: {sorted(missing)}")
    return selected


def processed_sample_root(value):
    """A new audit can import source copies without changing data/raw."""
    destination = (ROOT / value).resolve()
    if not destination.is_relative_to((ROOT / "data/processed").resolve()):
        raise ValueError("Custom sample root must stay under data/processed")
    return destination


def selection_class_ids(plan, file_ids, all_frames, sample_root):
    """A frozen development plan cannot expand to unapproved participants or raw writes."""
    if plan.get("schema_version") != 1 or not all_frames or not sample_root:
        raise ValueError("A selection plan requires complete frames and a processed sample root")
    if not set(file_ids) <= set(plan["download_file_ids"]):
        raise ValueError("Requested archive is outside the frozen development download plan")
    ids = plan["selected_class_ids"]
    if not isinstance(ids,list) or not ids:
        raise ValueError("Selection plan has no class IDs")
    select_sequences([f"validation/front/{value}" for value in ids],0,ids)
    return ids


def prefetch_sequence(remote, frames, next_offset):
    """Read adjacent selected local ZIP entries together, up to the next entry header."""
    spans = []
    for frame in sorted(frames, key=lambda item: item.header_offset):
        start = frame.header_offset
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], next_offset[start])
        else:
            spans.append((start, next_offset[start]))
    for start, end in spans:
        remote.seek(start)
        remote.read(end - start)


def source_target(sample_root, file_id, info):
    # Flatten source names to prevent archive paths escaping the output root.
    name = hashlib.sha256(info.filename.encode()).hexdigest()[:16] + Path(info.filename).suffix
    return sample_root / str(file_id) / name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-id", type=int, nargs="+", required=True)
    parser.add_argument("--samples", type=int, default=0, help="Sample this many sequences per archive")
    selection_args = parser.add_mutually_exclusive_group()
    selection_args.add_argument("--class-id", nargs="+", help="Explicit four-digit front-view class IDs")
    selection_args.add_argument("--selection-file", help="Frozen class selection and development archive allowlist")
    parser.add_argument("--sample-root", help="New source-copy directory under data/processed")
    parser.add_argument("--all-frames", action="store_true", help="Download every frame in selected sequences")
    parser.add_argument("--audit-dir", default="data/processed/nationalcsl_dp_audit")
    parser.add_argument("--max-range-bytes", type=int)
    parser.add_argument("--prior-requested-bytes", type=int, default=0)
    args = parser.parse_args()
    raw = ROOT / "data/raw/nationalcsl_dp_v3"
    plan = None
    if args.selection_file:
        plan = json.loads(Path(args.selection_file).read_text(encoding="utf-8"))
        args.class_id = selection_class_ids(plan,args.file_id,args.all_frames,args.sample_root)
        if plan.get('protocol_path') and hashlib.sha256((ROOT/plan['protocol_path']).read_bytes()).hexdigest()!=plan['protocol_sha256']:
            raise ValueError('Frozen protocol differs from the approved download plan')
    sample_root = processed_sample_root(args.sample_root) if args.sample_root else raw / "samples"
    if args.class_id is not None:
        # Check IDs before touching the network or creating an output run.
        select_sequences([f"validation/front/{value}" for value in args.class_id], args.samples,
                         args.class_id)
    audit = (ROOT / args.audit_dir).resolve()
    if not audit.is_relative_to((ROOT / "data/processed").resolve()):
        raise ValueError("Audit output must stay under data/processed")
    if args.samples < 0:
        raise ValueError("Sample count cannot be negative")
    metadata_path = raw / "article_v3.json"
    if args.sample_root and not metadata_path.exists():
        raise FileNotFoundError("Pinned metadata must already exist; processed-only mode cannot write raw")
    metadata_bytes = metadata_path.read_bytes() if metadata_path.exists() else fetch_small(
        "https://api.figshare.com/v2/articles/27261843/versions/3"
    )
    if plan and hashlib.sha256(metadata_bytes).hexdigest() != plan["metadata_sha256"]:
        raise ValueError("Pinned metadata differs from the frozen selection plan")
    if not args.sample_root:
        new_file(metadata_path, metadata_bytes)
    metadata = json.loads(metadata_bytes)
    files = {f["id"]: f for f in metadata["files"]}
    for item in metadata["files"]:
        if item["name"] in ("gloss.csv", "FrameExtractor.zip"):
            path = raw / f"{item['id']}_{item['name']}"
            if not path.exists():
                if args.sample_root:
                    raise FileNotFoundError("Pinned source metadata/labels must exist in processed-only mode")
                data = fetch_small(item["download_url"])
                if len(data) != item["size"] or hashlib.md5(data).hexdigest() != item["computed_md5"]:
                    raise ValueError("Source size/checksum mismatch")
                new_file(path, data)
    audit.mkdir(parents=True, exist_ok=True)
    for file_id in args.file_id:
        item = files[file_id]
        print(f"Inspecting {file_id} {item['name']} ({item['size']} bytes)", flush=True)
        budget=plan.get('remote_max_bytes',96*1024*1024) if plan else 96*1024*1024
        if not 0 <= args.prior_requested_bytes < budget:
            raise ValueError("Invalid remaining transfer budget")
        remote = HTTPRangeFile(item["download_url"], item["size"], max_bytes=budget-args.prior_requested_bytes,
                               max_range_bytes=args.max_range_bytes)
        state = dict(completed=False,frames_verified=0,image_bytes_verified=0)
        if plan and plan.get('write_transfer_stats'):
            def save_transfer(source=remote,status=state,target=audit/f'{file_id}_transfer.json',identifier=file_id):
                result=dict(file_id=identifier,**status,prior_requested_bytes=args.prior_requested_bytes,transferred_bytes=source.transferred,
                            requested_bytes=source.requested_bytes,request_count=source.request_count,
                            retries=source.retry_count,failed_attempts=source.failed_attempts)
                new_file(target,json.dumps(result,indent=2).encode('utf-8'))
            atexit.register(save_transfer)
        with zipfile.ZipFile(remote) as archive:
            entries = archive.infolist()
            output = io.StringIO(newline="")
            writer = csv.writer(output)
            writer.writerow(["member", "size", "compressed_size", "crc32"])
            for info in entries:
                writer.writerow([info.filename, info.file_size, info.compress_size, f"{info.CRC:08x}"])
            inventory_bytes = output.getvalue().encode("utf-8")
            if plan and hashlib.sha256(inventory_bytes).hexdigest() != plan["inventory_sha256_by_file_id"][str(file_id)]:
                raise ValueError("Remote archive inventory changed since the class plan was frozen")
            new_file(audit / f"{file_id}_members.csv", inventory_bytes)
            suffixes = {}
            sequences = {}
            for info in entries:
                if info.is_dir():
                    continue
                suffix = Path(info.filename).suffix.lower()
                suffixes[suffix] = suffixes.get(suffix, 0) + 1
                if suffix in (".jpg", ".jpeg", ".png"):
                    sequences.setdefault(str(Path(info.filename).parent), []).append(info)
            print(json.dumps({"entries": len(entries), "suffixes": suffixes,
                              "sequences": len(sequences), "examples": [i.filename for i in entries[:12]]}), flush=True)
            selected = select_sequences(sequences, args.samples, args.class_id)
            new_file(audit / f"{file_id}_selection.json", json.dumps({
                "scope": plan.get('scope',"Development data audit only; not an evaluation split") if plan else "Development data audit only; not an evaluation split",
                "file_id": file_id,
                "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
                "requested_class_ids": args.class_id,
                "selected_sequences": selected,
                "all_frames": args.all_frames,
                "sample_root": str(sample_root.relative_to(ROOT)),
            }, indent=2).encode("utf-8"))
            manifest = []
            if args.max_range_bytes:
                offsets = sorted(i.header_offset for i in entries)
                next_offset = dict(zip(offsets, offsets[1:] + [archive.start_dir]))
            for sequence in selected:
                frames = sorted(sequences[sequence], key=lambda x: x.filename)
                if args.max_range_bytes and args.all_frames:
                    missing = [info for info in frames if not source_target(sample_root, file_id, info).is_file()]
                    prefetch_sequence(remote, missing, next_offset)
                indices = (range(len(frames)) if args.all_frames else
                           sorted(set(round(i * (len(frames) - 1) / 4) for i in range(5))))
                for index in indices:
                    info = frames[index]
                    target = source_target(sample_root, file_id, info)
                    if not target.exists():
                        if info.file_size > 10_000_000:
                            raise ValueError("Unexpectedly large image")
                        new_file(target, archive.read(info))  # zipfile verifies CRC
                    data = target.read_bytes()
                    if zipfile.crc32(data) != info.CRC:
                        raise ValueError(f"Existing source CRC mismatch: {target}")
                    if plan and plan.get('validate_rgb'):
                        from PIL import Image
                        with Image.open(io.BytesIO(data)) as decoded:
                            decoded.load()
                            if decoded.size!=(256,256) or decoded.mode!='RGB':
                                raise ValueError('Unexpected source RGB shape or mode')
                    state['frames_verified'] += 1
                    state['image_bytes_verified'] += len(data)
                    manifest.append({"file_id": file_id, "member": info.filename,
                                     "sequence": sequence, "sequence_frames": len(frames),
                                     "frame_index": index, "crc32": f"{info.CRC:08x}",
                                     "path": str(target.relative_to(ROOT)),
                                     "sha256": hashlib.sha256(data).hexdigest()})
            if plan and plan.get('expected_frames') is not None and len(manifest)!=plan['expected_frames']:
                raise ValueError('STOP: actual frame count differs from frozen inventory')
            if plan and plan.get('expected_image_bytes') is not None and state['image_bytes_verified']!=plan['expected_image_bytes']:
                raise ValueError('STOP: actual source bytes differ from frozen inventory')
            if manifest:
                new_file(audit / f"{file_id}_samples.json", json.dumps(manifest, indent=2).encode())
        state['completed'] = True
        print(f"Transferred {remote.transferred} bytes", flush=True)


if __name__ == "__main__":
    main()

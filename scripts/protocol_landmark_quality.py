"""Assign hands and verify the frozen protocol feature set without rendering images."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import yaml

from src.features.hand_assignment import assign_hands, longest_missing
from src.features.sequence_quality import coverage, validate_arrays, validate_pool


def load_arrays(path):
    # Load every field once. Per-frame access to a compressed NPZ re-inflates the field.
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def match_reference(records, previous):
    by_member = {r["member"]: r for r in records}
    if len(by_member) != len(records) or any(r["row"] != i for i, r in enumerate(records)):
        raise ValueError("Source member or array row is not unique and aligned")
    if len({r["member"] for r in previous}) != len(previous):
        raise ValueError("Duplicate historical source member")
    ids = []
    for i, old in enumerate(previous):
        new = by_member.get(old["member"])
        if (new is None or old["row"] != i or old["sha256"] != new["sha256"]
                or old["file_id"] != new["file_id"] or old["frame_index"] != new["frame_index"]):
            raise ValueError("Historical source identity mismatch")
        ids.append(new["row"])
    return np.asarray(ids, dtype=np.int64)


def verify_exact(current, previous, rows):
    if current.keys() != previous.keys():
        raise ValueError("Historical array names differ")
    for name, old in previous.items():
        new = current[name][rows]
        if old.dtype != new.dtype or not np.array_equal(old, new, equal_nan=True):
            raise ValueError(f"Historical values differ in {name}")


def assign_and_summarize(records, raw, config, roles):
    signer_role = {signer: role for role, signers in roles.items() for signer in signers}
    if len(signer_role) != sum(map(len, roles.values())):
        raise ValueError("A participant occurs in multiple roles")
    by_sequence = defaultdict(list)
    by_role = defaultdict(list)
    for i, r in enumerate(records):
        seq = r["sequence"].replace("\\", "/")
        by_sequence[seq].append(i)
        by_role[signer_role[seq.split("/")[0]]].append(i)

    side_ids = np.full((len(records), 2), -1, np.int64)
    assigned_xyz = np.full_like(raw["hand_xyz"], np.nan)
    assigned_mask = np.zeros_like(raw["hand_usable"])
    status_counts = {role: Counter() for role in roles}
    # The extractor verifies every source image is 256x256. Float64 scaling
    # reproduces the historical per-image pixel scaling before matching.
    scale = np.array([256, 256], dtype=float)
    for role, indices in by_role.items():
        for i in indices:
            ids, _, status = assign_hands(raw["hand_xyz"][i, :, 0, :2] * scale,
                                          raw["hand_usable"][i, :, 0], raw["pose_xyz"][i, 0, :, :2] * scale,
                                          raw["pose_usable"][i, 0], config["max_wrist_distance"],
                                          config["assignment_margin"])
            side_ids[i] = ids
            status_counts[role][status] += 1
            for side, detection in enumerate(ids):
                if detection >= 0:
                    assigned_xyz[i, side] = raw["hand_xyz"][i, detection]
                    assigned_mask[i, side] = raw["hand_usable"][i, detection]
    summaries = {role: dict(**coverage(ids, records, raw, side_ids), statuses=dict(status_counts[role]),
                            sequences=0, longest_missing_left=0, longest_missing_right=0,
                            longest_no_assigned_hand=0) for role, ids in by_role.items()}
    for seq, indices in by_sequence.items():
        s = summaries[signer_role[seq.split("/")[0]]]
        s["sequences"] += 1
        accepted = side_ids[indices] >= 0
        for label, valid in (("longest_missing_left", accepted[:, 0]),
                             ("longest_missing_right", accepted[:, 1]),
                             ("longest_no_assigned_hand", accepted.any(axis=1))):
            s[label] = max(s[label], longest_missing(valid))
    return dict(xyz=assigned_xyz, usable=assigned_mask, side_to_detection=side_ids), summaries


def finish_protocol_features(root, config):
    started = time.perf_counter()
    protocol_file = root / config["protocol_path"]
    if hashlib.sha256(protocol_file.read_bytes()).hexdigest() != config["protocol_sha256"]:
        raise ValueError("Frozen protocol checksum mismatch")
    protocol = yaml.safe_load(protocol_file.read_text(encoding="utf-8"))
    if config["output_dir"] != protocol["feature_dir"] or config["prior_output_dir"] != protocol["historical_features"]:
        raise ValueError("Unexpected feature directory")
    if config.get("save_visualizations", True) or config.get("sequence_visualizations", True):
        raise ValueError("Protocol analysis requires disabled visualizations")
    base, prior = root / config["output_dir"], root / config["prior_output_dir"]
    assigned_path, report_path = base / "assigned_hands.npz", base / "sequence_summary.json"
    if assigned_path.exists() or report_path.exists():
        raise FileExistsError("Analysis outputs already exist")
    if yaml.safe_load((base / "config.yaml").read_text(encoding="utf-8")) != config:
        raise ValueError("Extraction config changed before hand assignment")
    records = json.loads((base / "records.json").read_text(encoding="utf-8"))
    validate_pool(records, config)
    raw = load_arrays(base / "landmarks.npz")
    validate_arrays(raw, len(records))
    for prefix, slots, npts in (("hand", 2, 21), ("pose", 1, 33)):
        for field in ("visibility", "presence"):
            arr = raw[f"{prefix}_{field}"]
            if arr.shape != (len(records), slots, npts) or arr.dtype != np.float32:
                raise ValueError("Invalid confidence array")
    pose_expected = (raw["pose_in_frame"] & (raw["pose_visibility"] >= config["pose_visibility_threshold"])
                     & (raw["pose_presence"] >= config["pose_presence_threshold"]))
    if not np.array_equal(pose_expected, raw["pose_usable"]) or not np.array_equal(raw["hand_in_frame"], raw["hand_usable"]):
        raise ValueError("Point validity differs from the frozen thresholds")
    previous = json.loads((prior / "records.json").read_text(encoding="utf-8"))
    old_scope = yaml.safe_load((prior / "config.yaml").read_text(encoding="utf-8"))
    validate_pool(previous, old_scope)
    old_rows = match_reference(records, previous)
    old_raw = load_arrays(prior / "landmarks.npz")
    verify_exact(raw, old_raw, old_rows)
    assigned, role_summary = assign_and_summarize(records, raw, config, protocol["roles"])
    old_assigned = load_arrays(prior / "assigned_hands.npz")
    verify_exact(assigned, old_assigned, old_rows)
    with assigned_path.open("xb") as f:
        np.savez_compressed(f, **assigned)
    extraction = json.loads((base / "extraction_runtime.json").read_text(encoding="utf-8"))
    elapsed = time.perf_counter() - started
    report = dict(by_role=role_summary, frames=len(records), sequences=sum(v["sequences"] for v in role_summary.values()),
                  historical_exact=dict(frames=len(previous), sequences=old_scope["expected_sequences"],
                                        raw_arrays=sorted(old_raw), assigned_arrays=sorted(old_assigned)),
                  timings_seconds=dict(extraction=extraction["seconds_through_source_check_and_output"],
                                       assignment_and_checks=elapsed,
                                       active_total=extraction["seconds_through_source_check_and_output"] + elapsed),
                  code_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               (Path(__file__), root / "src/features/hand_assignment.py",
                                root / "src/features/sequence_quality.py")})
    with report_path.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))

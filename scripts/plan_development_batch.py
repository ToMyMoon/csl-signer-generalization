"""Audit participant inventories and freeze a content-independent class sample.

Only directory metadata is read for non-development participants. Image quality,
word meaning and recognition results are not used to select the next batch.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import statistics
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.inspect_public_data import new_file


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_inventory(rows, signer, labels, expected_views):
    """Check actual archive paths, class IDs and one-based source frame indices."""
    groups = defaultdict(list)
    seen_members = set()
    non_images = Counter()
    duplicates = Counter()
    for row in rows:
        member = row["member"].replace("\\", "/")
        if member.endswith("/"):
            continue
        path = PurePosixPath(member)
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            non_images[path.suffix.lower()] += 1
            continue
        if len(path.parts) != 4 or path.parts[0] != signer:
            raise ValueError(f"Wrong participant or image path in {signer}: {member}")
        _, view, class_id, _ = path.parts
        if view not in expected_views or class_id not in labels:
            raise ValueError(f"Unknown view or label in {signer}: {member}")
        if not re.fullmatch(r"[0-9]+", path.stem) or int(path.stem) < 1:
            raise ValueError(f"Invalid source frame number: {member}")
        if int(row["size"]) <= 0 or int(row["compressed_size"]) < 0:
            raise ValueError(f"Invalid image sizes: {member}")
        key = (view, class_id)
        if member in seen_members:
            duplicates[key] += 1
        seen_members.add(member)
        groups[key].append(int(path.stem))
    if not groups:
        raise ValueError(f"No images in archive for {signer}")
    sequences, available = [], {view:set() for view in expected_views}
    for (view, class_id), frames in sorted(groups.items()):
        complete = sorted(frames) == list(range(1, len(frames) + 1))
        valid = complete and duplicates[(view, class_id)] == 0
        if valid:
            available[view].add(class_id)
        sequences.append({"signer_id":signer, "view":view, "class_id":class_id,
                          "sequence":f"{signer}/{view}/{class_id}",
                          "frames":len(frames), "frame_indices_complete":valid,
                          "duplicate_members":duplicates[(view,class_id)]})
    counts = [r["frames"] for r in sequences]
    summary = {"signer_id":signer, "views":{
        view:{"classes":sum(r["view"]==view for r in sequences),
              "complete_classes":len(available[view]),
              "missing_classes":sorted(set(labels)-{r["class_id"] for r in sequences if r["view"]==view})}
        for view in expected_views},
        "sequences":len(sequences), "images_listed":sum(counts),
        "frames_min":min(counts), "frames_median":statistics.median(counts),
        "frames_max":max(counts),
        "invalid_sequences":[r["sequence"] for r in sequences if not r["frame_indices_complete"]],
        "duplicate_image_members":sum(duplicates.values()),
        "non_image_suffixes":dict(non_images),
        "image_payloads_decoded":False}
    return summary, sequences, available


def select_classes(eligible, excluded, frame_counts, signers, seed, max_classes, max_frames):
    """Take a seeded hash-ranked prefix; never replace a costly class with an easier one."""
    if max_classes < 1 or max_frames < 1 or not signers:
        raise ValueError("Positive class/frame limits and development signers are required")
    candidates = set(eligible) - set(excluded)
    ranked = sorted(candidates, key=lambda c:(
        hashlib.sha256(f"{seed}:{c}".encode("utf-8")).hexdigest(), c))
    selected, frames = [], 0
    reason = "eligible_classes_exhausted"
    for class_id in ranked:
        cost = sum(frame_counts[(signer,class_id)] for signer in signers)
        if cost < 1:
            raise ValueError("Invalid sequence frame cost")
        if len(selected) == max_classes:
            reason = "class_limit"
            break
        if frames + cost > max_frames:
            reason = "frame_limit_prefix_stop"
            break
        selected.append(class_id)
        frames += cost
    if not selected:
        raise ValueError("Budget admits no class; adjust the declared budget in a new plan")
    return selected, frames, reason, ranked


def csv_data(fields, rows):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = (ROOT/args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    destination = (ROOT/config["catalog_dir"]).resolve()
    if not destination.is_relative_to((ROOT/"data/processed").resolve()):
        raise ValueError("Catalog output must stay under data/processed")
    metadata_path, labels_path = ROOT/config["metadata"], ROOT/config["labels"]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["version"] != 3:
        raise ValueError("This plan requires pinned dataset version 3")
    files = {f["id"]:f for f in metadata["files"]}
    with labels_path.open(encoding="utf-8-sig",newline="") as stream:
        label_rows = list(csv.reader(stream))[1:]
    labels = {row[0]:row[1] for row in label_rows}
    if len(labels) != len(label_rows) or any(not re.fullmatch(r"[0-9]{4}", c) for c in labels):
        raise ValueError("Duplicate or invalid label IDs")
    prior_path = ROOT/config["prior_dataset"]
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    if not set(config["development_signers"]) <= set(prior["signers"]):
        raise ValueError("New image download may only use established development signers")
    summaries, all_sequences, all_fronts, inventory_hashes = [], [], [], {}
    for signer, archive in config["archives"].items():
        path = ROOT/archive["inventory"]
        item = files[archive["file_id"]]
        if item["name"] != signer+".zip":
            raise ValueError(f"Pinned archive filename disagrees with participant: {signer}")
        with path.open(encoding="utf-8",newline="") as stream:
            summary, sequences, available = audit_inventory(
                csv.DictReader(stream), signer, labels, config["expected_views"])
        summary["file_id"] = archive["file_id"]
        summary["archive_bytes"] = item["size"]
        summaries.append(summary)
        all_sequences.extend(sequences)
        all_fronts.append(available["front"])
        inventory_hashes[archive["inventory"]] = digest(path)
        print(f"Audited {signer}: {summary['sequences']} sequences, {summary['images_listed']} listed images",flush=True)
    common = set.intersection(*all_fronts)
    counts = {(r["signer_id"],r["class_id"]):r["frames"]
              for r in all_sequences if r["view"]=="front" and r["frame_indices_complete"]}
    rule = config["selection"]
    if rule["algorithm"] != "sha256_rank_v1" or rule["semantic_or_quality_filter"] != "none":
        raise ValueError("Unsupported class selection rule")
    selected, estimated, stop, ranked = select_classes(
        common, prior["class_ids"], counts, config["development_signers"],
        rule["data_selection_seed"], rule["max_new_classes"], rule["max_development_frames"])
    catalog = {"scope":"Directory metadata audit, not decoded data or an evaluation split",
               "metadata_sha256":digest(metadata_path), "labels_sha256":digest(labels_path),
               "inventory_sha256":inventory_hashes, "signers":summaries,
               "common_complete_front_classes":len(common),
               "all_signer_ids_unique":len(set(config["archives"]))==len(summaries),
               "physical_identity_independently_verified":False,
               "formal_split_created":False}
    selection = {"schema_version":1,"scope":"Development-only complete front sequences",
                 "algorithm":"sha256_rank_v1", "seed":rule["data_selection_seed"],
                 "ranking_expression":"SHA256(UTF8(str(seed) + ':' + four_digit_class_id)), then class ID",
                 "eligible_classes":len(ranked),"eligible_order_sha256":hashlib.sha256('\n'.join(ranked).encode()).hexdigest(),
                 "excluded_prior_class_ids":prior["class_ids"],
                 "selected_class_ids":selected,"class_count":len(selected),
                 "estimated_development_frames":estimated,"stop_reason":stop,
                 "download_file_ids":[config["archives"][s]["file_id"] for s in config["development_signers"]],
                 "development_signers":config["development_signers"],
                 "metadata_sha256":digest(metadata_path),"config_sha256":digest(config_path),
                 "prior_dataset_sha256":digest(prior_path),
                 "catalog_inventory_sha256":inventory_hashes,
                 "inventory_sha256_by_file_id":{
                     str(a["file_id"]):inventory_hashes[a["inventory"]] for a in config["archives"].values()},
                 "download":config["download"],
                 "not_a_final_vocabulary":True,"training_seed_policy_changed":False}
    candidates = [{"rank":i+1,"class_id":c,"label":labels[c],
                   "development_frames":sum(counts[(s,c)] for s in config["development_signers"]),
                   "eligible_in_catalogued_signers":len(summaries)} for i,c in enumerate(selected)]
    new_file(destination/"sequence_inventory.csv",csv_data(list(all_sequences[0]),all_sequences))
    new_file(destination/"catalog.json",json.dumps(catalog,ensure_ascii=False,indent=2).encode("utf-8"))
    new_file(destination/"selection.json",json.dumps(selection,ensure_ascii=False,indent=2).encode("utf-8"))
    new_file(destination/"selected_classes.csv",csv_data(list(candidates[0]),candidates))
    print(json.dumps({"catalogued_signers":len(summaries),"common_classes":len(common),
                      "new_classes":len(selected),"estimated_new_frames":estimated,
                      "stop_reason":stop,"selected_class_ids":selected},ensure_ascii=False))


if __name__ == "__main__":
    main()

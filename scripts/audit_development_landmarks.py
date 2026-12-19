"""Audit a complete development pool and build bounded diagnostic contact sheets."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.hand_assignment import longest_missing
from src.features.sequence_quality import validate_pool, validate_arrays, coverage
from scripts.extract_landmarks import draw_points, HAND_EDGES, POSE_EDGES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_arrays(path):
    # NPZ fields decompress on access; cache once before per-frame checks.
    with np.load(path) as archive:
        return {key:archive[key] for key in archive.files}


def save_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def save_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config_path = ROOT/args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base, report = ROOT/config["output_dir"], ROOT/config["quality_report_dir"]
    if not base.resolve().is_relative_to((ROOT/"data/processed").resolve()) or not report.resolve().is_relative_to((ROOT/"outputs").resolve()):
        raise ValueError("Outputs must stay under processed data and outputs")
    review = report/"review"
    if review.exists() or (report/"quality_summary.json").exists():
        raise FileExistsError("Quality report already exists; choose a fresh run")
    records = json.loads((base/"records.json").read_text(encoding="utf-8"))
    raw = load_arrays(base/"landmarks.npz")
    assigned = load_arrays(base/"assigned_hands.npz")
    diagnostics = json.loads((base/"assignment_records.json").read_text(encoding="utf-8"))
    extraction = json.loads((base/"summary.json").read_text(encoding="utf-8"))
    validate_pool(records, config)
    validate_arrays(raw, len(records))
    assignment = assigned["side_to_detection"]
    if assignment.shape != (len(records),2) or not np.isin(assignment, [-1,0,1]).all():
        raise ValueError("Invalid side assignment")
    if ((assignment[:,0]>=0)&(assignment[:,0]==assignment[:,1])).any():
        raise ValueError("One detection was assigned to both sides")
    for i, record in enumerate(records):
        if record["row"] != i or diagnostics[i]["row"] != i:
            raise ValueError("Records and arrays are misaligned")
        if digest(ROOT/record["path"]) != record["sha256"]:
            raise ValueError("Source frame checksum changed")
        for side, detection in enumerate(assignment[i]):
            if detection < 0:
                if not np.isnan(assigned["xyz"][i,side]).all() or assigned["usable"][i,side].any():
                    raise ValueError("Rejected assignment was filled")
            elif not (np.array_equal(assigned["xyz"][i,side],raw["hand_xyz"][i,detection],equal_nan=True)
                      and np.array_equal(assigned["usable"][i,side],raw["hand_usable"][i,detection])):
                raise ValueError("Assigned values differ from their source detection")
    pose_expected = raw["pose_in_frame"] & (raw["pose_visibility"]>=config["pose_visibility_threshold"]) & (raw["pose_presence"]>=config["pose_presence_threshold"])
    if not np.array_equal(pose_expected,raw["pose_usable"]) or not np.array_equal(raw["hand_in_frame"],raw["hand_usable"]):
        raise ValueError("Usability masks differ from the configured policy")
    with (ROOT/config["labels"]).open(encoding="utf-8-sig", newline="") as stream:
        labels = {r[0]:r[1] for r in list(csv.reader(stream))[1:]}
    groups, signers, classes = defaultdict(list),defaultdict(list),defaultdict(list)
    for i, record in enumerate(records):
        signer, _, class_id = record["sequence"].replace("\\","/").split("/")
        groups[record["sequence"]].append(i)
        signers[signer].append(i)
        classes[class_id].append(i)
    seq_rows = []
    for sequence, indices in sorted(groups.items()):
        stats = coverage(indices,records,raw,assignment)
        valid = assignment[indices]>=0
        seq_rows.append(dict(sequence=sequence.replace("\\","/"),
                             signer_id=sequence.replace("\\","/").split("/")[0],
                             class_id=sequence.replace("\\","/").split("/")[-1],
                             **stats, longest_no_assigned_hand=longest_missing(valid.any(axis=1)),
                             longest_missing_left=longest_missing(valid[:,0]),
                             longest_missing_right=longest_missing(valid[:,1])))
    class_rows = [dict(class_id=c,label=labels[c],sequences=len({records[i]["sequence"] for i in indices}),
                       **coverage(indices,records,raw,assignment)) for c,indices in sorted(classes.items())]
    signer_rows = [dict(signer_id=s,**coverage(indices,records,raw,assignment)) for s,indices in sorted(signers.items())]

    # Compare exactly the same immutable source frames, never match by row number.
    prior = ROOT/config["prior_output_dir"]
    old_records = json.loads((prior/"records.json").read_text(encoding="utf-8"))
    old_summary = json.loads((prior/"summary.json").read_text(encoding="utf-8"))
    old_arrays = load_arrays(prior/"landmarks.npz")
    lookup = {r["member"]:r for r in records}
    old_ids, new_ids = [],[]
    for r in old_records:
        match = lookup[r["member"]]
        if r["sha256"] != match["sha256"]:
            raise ValueError("Historical reference has a different source image")
        old_ids.append(r["row"]);new_ids.append(match["row"])
    different = np.zeros(len(old_ids),bool)
    difference_by_array = {}
    for key in old_arrays:
        a,b = old_arrays[key][old_ids],raw[key][new_ids]
        equal = np.isclose(a,b,rtol=0,atol=0,equal_nan=True).reshape(len(old_ids),-1).all(axis=1)
        difference_by_array[key] = int((~equal).sum())
        different |= ~equal
    max_deltas = {}
    for key in ("hand_xyz","pose_xyz"):
        a,b = old_arrays[key][old_ids],raw[key][new_ids]
        valid = np.isfinite(a)&np.isfinite(b)
        max_deltas[key] = float(np.max(np.abs(a[valid]-b[valid]))) if valid.any() else None
    setting_keys = ("seed","num_hands","min_detection_confidence","min_presence_confidence",
                    "pose_visibility_threshold","pose_presence_threshold","hand_detection_confidence","hand_crop")
    comparison = dict(frames=len(old_ids),
                      same_model_hashes=extraction["models"]==old_summary["models"],
                      same_extraction_settings=all(config.get(k)==old_summary["config"].get(k) for k in setting_keys),
                      same_packages=extraction["packages"]==old_summary["packages"],
                      exact_all_array_match_frames=int((~different).sum()),
                      differing_frames_by_array=difference_by_array,max_absolute_xyz_difference=max_deltas)
    before = json.loads((report/"source_before.json").read_text(encoding="utf-8"))
    protected = all((ROOT/p).is_file() and digest(ROOT/p)==value for p,value in before.items())
    raw_before = {p.replace("\\","/") for p in before if p.replace("\\","/").startswith("data/raw/")}
    raw_now = {p.relative_to(ROOT).as_posix() for p in (ROOT/"data/raw/nationalcsl_dp_v3").rglob('*') if p.is_file()}
    if not protected or raw_before!=raw_now:
        raise ValueError("Protected sources or historical outputs changed")

    # Review flags identify candidates for inspection, not errors or exclusions.
    candidates = defaultdict(list)
    jumps = []
    for i,r in enumerate(records):
        count = r["hands_detected"]
        if count==0: candidates["no_raw_hands"].append(i)
        if diagnostics[i]["status"]=="ambiguous": candidates["ambiguous_assignment"].append(i)
        if count==2 and (assignment[i]<0).any(): candidates["two_raw_not_both_assigned"].append(i)
        if (raw["hand_detected"][i]&~raw["hand_usable"][i].all(axis=1)).any(): candidates["partial_hand_points"].append(i)
        if (assignment[i]>=0).all() and raw["hand_usable"][i].all(): candidates["control_both_usable"].append(i)
    for sequence,indices in groups.items():
        for a,b in zip(indices[:-1],indices[1:]):
            for side in range(2):
                if assignment[a,side]>=0 and assignment[b,side]>=0:
                    distance = float(np.linalg.norm(assigned["xyz"][b,side,0,:2]-assigned["xyz"][a,side,0,:2]))
                    if distance>config["diagnostic_jump_threshold_image_units"]:
                        jumps.append(dict(sequence=sequence.replace("\\","/"),row=b,previous_row=a,side=side,displacement=distance))
    candidates["large_wrist_jump"] = [e["row"] for e in sorted(jumps,key=lambda e:-e["displacement"])]
    selected, chosen = [],set()
    for category in ("no_raw_hands","ambiguous_assignment","two_raw_not_both_assigned",
                     "partial_hand_points","large_wrist_jump","control_both_usable"):
        ids = candidates[category]
        if category!="large_wrist_jump":
            ids = sorted(ids,key=lambda i:(abs(records[i]["frame_index"]-(records[i]["sequence_frames"]-1)/2)/records[i]["sequence_frames"],records[i]["member"]))
        seen_sequences = set()
        for i in ids:
            if i in chosen or records[i]["sequence"] in seen_sequences: continue
            selected.append(dict(category=category,row=i,member=records[i]["member"],
                                 sequence=records[i]["sequence"].replace("\\","/"),
                                 frame_index=records[i]["frame_index"],status=diagnostics[i]["status"]))
            chosen.add(i);seen_sequences.add(records[i]["sequence"])
            if len(seen_sequences)>=config["review_cases_per_category"]: break
    review.mkdir()

    def review_tile(i):
        r = records[i]
        with Image.open(ROOT/r["path"]) as source:
            original = source.convert("RGB")
        raw_overlay, side_overlay = original.copy(),original.copy()
        pose = {key:raw[f"pose_{key}"][i] for key in ("xyz","detected","usable")}
        raw_hand = {key:raw[f"hand_{key}"][i] for key in ("xyz","detected","usable")}
        side_hand = dict(xyz=assigned["xyz"][i],usable=assigned["usable"][i],detected=assignment[i]>=0)
        for overlay,hand,colors in ((raw_overlay,raw_hand,["yellow","magenta"]),(side_overlay,side_hand,["lime","red"])):
            draw_points(overlay,pose,POSE_EDGES,["cyan"])
            draw_points(overlay,hand,HAND_EDGES,colors)
        tile = Image.new("RGB",(768,286),"white")
        for column,image in enumerate((original,raw_overlay,side_overlay)): tile.paste(image,(column*256,30))
        ImageDraw.Draw(tile).text((4,5),f"{r['member']}  raw={r['hands_detected']} {diagnostics[i]['status']}",fill="black")
        return tile

    pages = []
    for start in range(0,len(selected),5):
        cases = selected[start:start+5]
        sheet = Image.new("RGB",(768,len(cases)*310),"white")
        for j,case in enumerate(cases):
            ImageDraw.Draw(sheet).text((4,j*310),f"{start+j+1}: {case['category']} | original / raw slots / pose-defined L-R",fill="black")
            sheet.paste(review_tile(case["row"]),(0,j*310+22))
        name = f"review_{len(pages)+1:02d}.jpg"
        sheet.save(review/name,quality=95)
        pages.append(name)
    contexts, seen = [],set()
    for case in selected:
        if case["category"]=="control_both_usable" or case["sequence"] in seen: continue
        indices = groups[records[case["row"]]["sequence"]]
        sheet = Image.new("RGB",(1536,((len(indices)+3)//4)*156),"white")
        for j,i in enumerate(indices):
            tile = review_tile(i).resize((384,143))
            sheet.paste(tile,((j%4)*384,(j//4)*156+13))
            ImageDraw.Draw(sheet).text(((j%4)*384+4,(j//4)*156),f"frame {records[i]['frame_index']+1}",fill="black")
        name=f"context_{len(contexts)+1:02d}.jpg"
        sheet.save(review/name,quality=95)
        contexts.append(dict(file=name,sequence=case["sequence"]))
        seen.add(case["sequence"])
        if len(contexts)==6: break
    save_csv(report/"per_signer.csv",signer_rows)
    save_csv(report/"per_class.csv",class_rows)
    save_csv(report/"per_sequence.csv",seq_rows)
    save_json(report/"review_cases.json",selected)
    save_json(report/"large_wrist_jumps.json",sorted(jumps,key=lambda e:-e["displacement"]))
    summary = dict(scope="Development coverage and consistency diagnostics, not detection or recognition accuracy",
                   frames=len(records),classes=len(classes),sequences=len(groups),
                   overall=coverage(list(range(len(records))),records,raw,assignment),
                   by_signer=signer_rows,by_class=class_rows,per_sequence=seq_rows,
                   assignment_status_counts=dict(Counter(d['status'] for d in diagnostics)),
                   historical_reference=comparison,protected_source_and_old_outputs_unchanged=protected,
                   raw_file_set_unchanged=raw_before==raw_now,
                   structural_arrays_masks_and_assignments_verified=True,
                   extraction_timing=extraction["timing"],
                   process_timing=json.loads((report/"process_timing.json").read_text(encoding="utf-8-sig")),
                   large_jump_events=len(jumps),large_jump_threshold=config["diagnostic_jump_threshold_image_units"],
                   longest_no_assigned_hand=max(s['longest_no_assigned_hand'] for s in seq_rows),
                   sequences_with_no_assigned_hand=sum(s['assigned_zero']==s['frames'] for s in seq_rows),
                   diagnostic_review_pages=pages,context_sequences=contexts,
                   config_sha256=digest(config_path),
                   input_artifact_sha256={p.name:digest(p) for p in (base/"landmarks.npz",base/"assigned_hands.npz",base/"records.json")},
                   code_sha256={p:digest(ROOT/p) for p in ('scripts/extract_landmarks.py','scripts/analyze_sequences.py','scripts/audit_development_landmarks.py','src/features/sequence_quality.py','src/features/hand_assignment.py','src/features/landmark_quality.py','src/features/hand_crop.py')})
    save_json(report/"quality_summary.json",summary)
    sections = ['<!doctype html><meta charset="utf-8"><title>Development landmark audit</title>',
                '<style>body{font:16px sans-serif;max-width:1100px;margin:30px auto}img{max-width:100%}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #bbb}</style>',
                '<h1>47 类开发池关键点检查</h1><p>仅为模型输出与几何一致性诊断，没有检测真值或识别成绩。绿色／红色为身体参考下的左右匹配；黄色／紫色为原始检测槽位。缺失不填补，单手输出不自动判错。</p>',
                '<p><a href="per_class.csv">逐类统计</a> · <a href="per_sequence.csv">逐序列统计</a> · <a href="quality_summary.json">完整统计与耗时</a></p>']
    for name in pages: sections.append(f'<h2>{html.escape(name)}</h2><img src="review/{name}">')
    for context in contexts: sections.append(f'<h2>{html.escape(context["sequence"])}</h2><p>完整公开序列；按帧索引排列，不代表真实时间间隔。</p><img src="review/{context["file"]}">')
    with (report/"review.html").open("x",encoding="utf-8") as stream: stream.write('\n'.join(sections))
    print(json.dumps({k:summary[k] for k in ('overall','assignment_status_counts','historical_reference','process_timing','large_jump_events','longest_no_assigned_hand','sequences_with_no_assigned_hand')},ensure_ascii=True))


if __name__=="__main__":
    main()

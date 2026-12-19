"""Report proxy location accuracy, masking tradeoffs and simulated landmark gaps."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_location_controls import PLAN, read_config, read_json, output_path, sha, write_json
from src.features.gruber_regions import REGIONS


def read_cache(root, key):
    return torch.load(root/(key+".pt"),mmap=True,weights_only=True).numpy()


def save_rows(file, rows):
    with file.open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(v, observed, target):
    top = int(v.argmax()) if observed and v.sum()>0 else -1
    return dict(hit=int(top in target), mass=float(v[target].sum()) if observed else 0.,
                highest=REGIONS[top] if top>=0 else ("zero" if observed else "missing"))


def summarize(rows):
    return dict(n=len(rows),hit=sum(r["hit"] for r in rows),mass=float(np.mean([r["mass"] for r in rows])),
                missing=sum(r["highest"]=="missing" for r in rows),
                zero=sum(r["highest"]=="zero" for r in rows),
                opposite_zero=sum(r["opposite_zero"] for r in rows),
                outer_zero=sum(r["outer_zero"] for r in rows))


def evaluate_positions(root, labels):
    meta = read_json(root/"index.json")
    plan, review = meta["plan"],read_config(labels)
    active,span,seen,mask,face,added = [read_cache(root,k) for k in
                                         ("action","key","observed","mask","face","filled")]
    if np.any(added & face) or np.any(added & ~mask):
        raise ValueError("Invalid interpolated frame")
    ids = {(meta["labels"][s.split("/")[-1]],s.split("/")[0][-2:]):i for i,s in enumerate(meta["ids"])}
    report = dict(review_sha256=sha(labels),frames=int(mask.sum()),face_missing=int((mask & ~face).sum()),
                  repaired=int(added.sum()),repaired_sequences=int(added.any(1).sum()),
                  controls={},simulated=[])
    examples = []
    base = read_cache(root,"e6").reshape(*mask.shape,2,15)
    for m in plan["conditions"]:
        values = read_cache(root,m).reshape(*mask.shape,2,15)
        changed = (np.abs(values-base).max(-1)>1e-6) & mask[...,None]
        rows = []
        for word, indices in review["frames"].items():
            target = [REGIONS.index(r) for r in plan["review"][word]]
            for person, frame in zip(review["people"],indices,strict=True):
                i = ids[word,person]
                t = frame-1
                h = 0 if person in review["left"].get(word,[]) else 1
                if not mask[i,t]:
                    raise ValueError("Frame is padding")
                end = int(mask[i].sum())-1
                # Use both endpoints with equal frame weights for the inactivity check.
                rows.append(dict(method=m,word=word,signer=person,frame=frame,slot=h,
                   sample=meta["ids"][i],observed=int(seen[i,t,h]),face=int(face[i,t]),
                   repaired=int(added[i,t]),action_keep=int(active[i,t,h]),span_keep=int(span[i,t]),
                   opposite_zero=int(values[i,t,1-h].sum()==0),
                   outer_zero=int((values[i,[0,end],h].sum(-1)==0).sum()),
                   **score(values[i,t,h],seen[i,t,h],target)))
        examples.extend(rows)
        report["controls"][m] = dict(all=summarize(rows),
            active_kept=sum(r["action_keep"] for r in rows),key_kept=sum(r["span_keep"] for r in rows),
            groups={g:summarize([r for r in rows if r["word"] in review[g]]) for g in ("previous","additional")},
            words={w:summarize([r for r in rows if r["word"]==w]) for w in review["frames"]},
            changed_hands=int(changed.sum()),changed_clips=int(changed.any((1,2)).sum()),
            zero_observed=int(((values.sum(-1)==0)&seen).sum()))
    for gap in range(1,plan["gap"]+1):
        for m in ("previous","fill"):
            records = [r for r in meta["errors"] if r["method"]==m and r["gap"]==gap]
            n = sum(r["n"] for r in records)
            hands = sum(r["hands"] for r in records)
            report["simulated"].append(dict(gap=gap,method=m,n=n,hands=hands,
                mean_error_h=sum(r["error_sum"] for r in records)/n,
                mean_l1=sum(r["l1_sum"] for r in records)/hands))
    save_rows(root/"frame_audit.csv",examples)
    write_json(root/"positions.json",report)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    parser.add_argument("--review",type=Path,default=ROOT/"configs/location_review_frames.yaml")
    args = parser.parse_args()
    report = evaluate_positions(output_path(read_config(args.config)["output"]),args.review)
    print({k:v for k,v in report.items() if k!="controls"})
    for m,v in report["controls"].items():
        print(m,v["all"],[p["hit"] for p in v["words"].values()],v["changed_clips"],v["zero_observed"])

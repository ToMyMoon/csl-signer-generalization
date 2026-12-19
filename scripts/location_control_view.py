"""Self-contained visual comparison for the 64 preselected review frames."""
import argparse
import base64
import csv
import json
from pathlib import Path

import numpy as np
import torch

from audit_location_controls import ROOT, PLAN, read_config, output_path, read_json, sha, REGIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    args = parser.parse_args()
    plan = read_config(args.config)
    root = output_path(plan["output"])
    meta = read_json(root/"index.json")
    rec = next(path for path in meta["features"] if path.endswith("/records.json"))
    records = {r["member"]:r for r in read_json(ROOT/rec)}
    samples = {}
    with (root/"frame_audit.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["method"]!="e6":
                continue
            sample = row["sample"]
            r = records[sample+"/%05d.jpg"%int(row["frame"])]
            image = ROOT/r["path"]
            if sha(image)!=r["sha256"]:
                raise ValueError("Unverified original")
            samples[sample] = dict(word=row["word"],signer=row["signer"],frame=int(row["frame"]),
                slot=int(row["slot"]),image=base64.b64encode(image.read_bytes()).decode(),
                observed=int(row["observed"]),face=int(row["face"]),filled=int(row["repaired"]),
                target=[REGIONS.index(k) for k in plan["review"][row["word"]]],conditions={})
    if len(samples)!=64:
        raise ValueError("Missing review frames")
    summary = []
    with (root/"report/summary.csv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            m = row["method"]
            values = torch.load(root/(m+".pt"),mmap=True,weights_only=True)
            preds = {}
            for f in plan["folds"]:
                ids = meta["splits"][str(f)]["val"]["ids"]
                for seed in plan["seeds"]:
                    y = np.load(root/f"{m}_s{seed}_f{f}/scores.npy").argmax(1)
                    for sid,label in zip(ids,y):
                        if sid in samples:
                            preds.setdefault(sid,[]).append(meta["labels"][meta["classes"][label]])
            for sid,s in samples.items():
                v = values[meta["ids"].index(sid),s["frame"]-1].reshape(2,15)[s["slot"]]
                s["conditions"][m] = dict(v=v.tolist(),pred=preds[sid])
            summary.append(row)
    payload = json.dumps(dict(summary=summary,samples=list(samples.values())),ensure_ascii=False,allow_nan=False)
    template = Path(__file__).with_name("location_control_view.html").read_text(encoding="utf-8")
    (root/"report/review.html").write_text(template.replace("/*data*/",payload),encoding="utf-8")


if __name__=="__main__":
    main()

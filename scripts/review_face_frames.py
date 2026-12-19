"""Build a standalone, offline V2 frame viewer using the original forward pass."""
import argparse
import base64
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.extract_region_diagnostics import checked_model, read_json, run_key, data_for
from src.features.gruber_regions import REGIONS, RECTANGLES
from src.training.baseline import read_config, tensors, setup, output_path
from src.training.final_protocol import load_freeze
from src.training.sanity import sha, write_json


def values(x):
    return np.round(x.detach().numpy().astype(float), 7).tolist()


def geometry(g, t):
    """Use model coordinates directly. Never mirror the hand or face for display."""
    width = g["side_half"][0,t] if "side_half" in g else g["half"][0,t].expand(2,-1,-1)
    return dict(center=values(g["shared"][0,t]), half=values(width),
                other=values(g["centers"][0,t,:,0,-1]), arm=float(g["arm_scale"][0,t]))


def audit_hand(g, v, t, h, target):
    """Check exact E6 representative point membership independently of soft scores."""
    ok = bool(g["hand_ok"][0,t,h])
    p = g["points"][0,t,h]
    pts = g["point_ok"][0,t,h]
    w = g["weights"][0,t,h]
    delta = (p[:,None] - g["centers"][0,t,h]).abs()
    inside = (delta <= g["half"][0,t]).all(-1) & pts[:,None] & g["rect_ok"][0,t,h]
    active = inside & (w[:,None] > 0)
    idx = [RECTANGLES.index(k) for k in target]
    score = v[0,t,h]
    best = int(score.argmax()) if ok and score.sum() > 0 else -1
    return dict(observed=int(ok), face_known=int(g["neutral_known"][0,t,h]),
                index_weight=float(w[1]) if ok else 0.,
                index_inside=int(inside[1,idx].any()), center_inside=int(inside[0,idx].any()),
                active_inside=int(active[:,idx].any()), zero_center_hit=int(inside[0].any() and w[0]==0),
                top=REGIONS[best] if best>=0 else ("no_score" if ok else "missing"),
                neutral=float(score[0]) if ok else None, head_face=float(score[1:9].sum()) if ok else None,
                focus=float(score[[REGIONS.index(k) for k in target]].sum()) if ok else None)


def sequence(data, sample, models, expected, plan, fold, rows):
    b = tensors([sample])
    vectors, geo = {}, {}
    for m, model in models.items():
        vectors[m], geo[m] = model.encoder.region_vectors(b, details=True)
        np.testing.assert_allclose(vectors[m][0].flatten(1).numpy(), expected[m], atol=1e-6)
        if not torch.isfinite(vectors[m]).all():
            raise ValueError("Invalid position vector")
    g = geo["e6"]
    word = data.labels[sample["class_id"]]
    person = sample["signer_id"].split("_")[-1]
    seq = dict(word=word, person=person, fold=fold, frames=[])
    for t, src in enumerate(sample["source_rows"]):
        rec = data.features.records[int(src)]
        path = ROOT/rec["path"]
        if (sha(path)!=rec["sha256"] or rec["frame_index"] != t or rec["sequence_frames"]!=len(sample["source_rows"])
                or rec["member"].rsplit("/",1)[0] != sample["sample_id"]):
            raise ValueError("Source frame, order or sequence changed")
        f = dict(jpg=base64.b64encode(path.read_bytes()).decode(), file=rec["member"],
                 source=int(src), face=values(b["face_xy"][0,t]), faceMask=b["face_mask"][0,t].tolist(),
                 body=bool(g["body_ok"][0,t]), points=values(g["points"][0,t]),
                 pointOK=g["point_ok"][0,t].tolist(), hands=g["hand_ok"][0,t].tolist(),
                 valid=g["rect_ok"][0,t].tolist(), weights=values(g["weights"][0,t]),
                 fixed=geometry(g,t), learned=geometry(geo["e8"],t),
                 score={m:values(v[0,t]) for m,v in vectors.items()})
        for name in ("hand","pose"):
            xy = b[name+"_xyz"][0,t,...,:2]
            f[name] = values(torch.where(b[name+"_mask"][0,t,...,None],xy,0.))
            f[name+"Mask"] = b[name+"_mask"][0,t].tolist()
        seq["frames"].append(f)
        for h in (0,1):
            r = dict(word=word, signer=person, fold=fold, frame=t+1, slot=h, source=int(src),
                     **audit_hand(g,vectors["e6"],t,h,plan["words"][word]))
            for m,v in vectors.items():
                r.update({m+"_"+key:float(v[0,t,h,i]) for i,key in enumerate(REGIONS)})
            rows.append(r)
    return seq


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT/"configs/face_frame_review.yaml")
    parser.add_argument("--output")
    args = parser.parse_args()
    load_freeze()
    plan = read_config(args.config)
    source = read_json(ROOT/plan["source"])
    root = ROOT/plan["diagnostics"]
    out = output_path(args.output or plan["output"])
    sequences, rows, hashes = [], [], {}
    for fold in plan["folds"]:
        meta = read_json(root/f"fold{fold}.json")
        models = {}
        for m in ("e5","e6","e8"):
            key = run_key(m,plan["seed"],fold)
            cfg = read_config(ROOT/source[key]["config"])
            setup(cfg)
            data = data_for(cfg)
            models[m], _ = checked_model(source[key],plan,key,meta["ids"])
            hashes[key] = source[key]["checkpoint_sha256"]
        samples, info = data.samples(fold,"val")
        if set(info["signers"]) & set(data.protocol["roles"]["test"]):
            raise ValueError("No test participants")
        with np.load(root/f"fold{fold}.npz") as ref:
            offsets = np.r_[0,np.cumsum(ref["val_lengths"])]
            cached = {m:ref[f"val_x_{m}_{plan['seed'] if m=='e8' else 0}"] for m in models}
        for i,sample in enumerate(samples):
            if data.labels[sample["class_id"]] in plan["words"]:
                expected = {k:v[offsets[i]:offsets[i+1]] for k,v in cached.items()}
                sequences.append(sequence(data,sample,models,expected,plan,fold,rows))
    people = sorted({s["person"] for s in sequences})
    if len(people)!=8 or len(sequences)!=32 or len({(s["word"],s["person"]) for s in sequences})!=32:
        raise ValueError("Incomplete review matrix")
    sequences.sort(key=lambda s:(list(plan["words"]).index(s["word"]),s["person"]))
    payload = dict(seqs=sequences, targets={k:[REGIONS.index(r) for r in v] for k,v in plan["words"].items()},
                   people=people, seed=plan["seed"])
    text = json.dumps(payload,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"frames.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"audit.json",dict(plan=plan,sequences=len(sequences),frames=len(rows)//2,
               checkpoints=hashes,script=sha(__file__),scores_checked=len(rows)*len(models)*len(REGIONS)))
    (out/"data.js").write_text("const DATA="+text+";",encoding="utf-8")
    render(out)
    print(len(sequences),"sequences",len(rows)//2,"frames",out)


def render(out):
    template = Path(__file__).with_name("face_frame_review.html")
    if template.is_file():
        data = (out/"data.js").read_text(encoding="utf-8")
        (out/"index.html").write_text(template.read_text(encoding="utf-8").replace("/*DATA*/",data),
                                     encoding="utf-8")


if __name__=="__main__":
    main()

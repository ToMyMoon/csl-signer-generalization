"""Cache development-only representations and compare short-gap repairs."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_development_supplement import read_json, run_key
from src.features.location_controls import controls, interpolate_face
from src.training.baseline import ProtocolData, build_model, read_config, output_path, setup, tensors
from src.training.final_protocol import load_freeze
from src.training.sanity import sha, write_json

PLAN = ROOT/"configs/location_controls_v2.yaml"


def hidden_errors(batch, gap, half, encoder):
    """One central eligible window per sequence per gap. Keep natural gaps intact."""
    ok = batch["face_mask"].all(-1) & batch["time_mask"] & (half>0)
    if ok.size(1)<gap+2:
        return []
    windows = ok.unfold(1,gap+2,1).all(-1)
    rows = torch.where(windows.any(1))[0]
    if not len(rows):
        return []
    middle = (batch["time_mask"].sum(1)-gap-2)/2
    dist = (torch.arange(windows.size(1))[None]-middle[:,None]).abs().masked_fill(~windows,torch.inf)
    prev = dist.argmin(1)[rows]
    times = prev[:,None]+1+torch.arange(gap)
    idx = (rows[:,None],times)
    mask = batch["face_mask"].clone()
    mask[idx] = False
    missing = dict(batch,face_mask=mask,face_xy=torch.where(mask[...,None],batch["face_xy"],0.))
    repaired,added = interpolate_face(missing,gap)
    if not added[idx].all():
        raise ValueError("Gap repair failed")
    hold = batch["face_xy"].clone()
    hold[idx] = hold[rows,prev][:,None]
    ideal = encoder.region_vectors(batch)[idx]
    values = []
    for label,xy in (("previous",hold),("fill",repaired["face_xy"])):
        error = (xy[idx]-batch["face_xy"][idx]).norm(dim=-1)/half[idx][...,None]
        loc = encoder.region_vectors(dict(batch,face_xy=xy))[idx]
        observed = batch["hand_mask"][idx].any(-1)
        delta = (loc-ideal).abs().sum(-1)[observed]
        values.append(dict(gap=gap,method=label,n=len(rows),error_sum=float(error.mean((1,2)).sum()),
                           hands=delta.numel(),l1_sum=float(delta.sum())))
    return values


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    config = parser.parse_args().config
    plan = read_config(config)
    load_freeze()
    source = read_json(ROOT/plan["source"])
    cfg = read_config(ROOT/source[run_key("e6",0,1)]["config"])
    setup(cfg)
    data = ProtocolData(cfg)
    model,_ = build_model(cfg,data.classes)
    enc = model.encoder.eval()
    table, splits = {}, {}
    for fold in plan["folds"]:
        splits[fold] = {}
        people = []
        for role,count in (("train",6),("val",2)):
            samples,info = data.samples(fold,role)
            ids = [s["sample_id"] for s in samples]
            if len(set(ids))!=count*200 or len(info["signers"])!=count:
                raise ValueError("Incomplete split")
            people.extend(info["signers"])
            splits[fold][role] = dict(ids=ids,info=info)
            if role=="val":
                table.update({s["sample_id"]:s for s in samples})
        if len(set(people))!=8 or set(people)&set(data.protocol["roles"]["test"]):
            raise ValueError("Signer leakage")
    if len(table)!=1600:
        raise ValueError("Validation folds overlap")
    ids = sorted(table)
    labels = {s:int(table[s]["target"]) for s in ids}
    n = max(len(x["time_mask"]) for x in table.values())
    features, errors = {}, []
    for i in range(0,len(ids),32):
        items = [table[s] for s in ids[i:i+32]]
        b = tensors(items)
        shape, locations, aux = controls(enc,b,plan)
        torch.testing.assert_close(torch.cat((shape,locations["e6"]),-1),enc(b),rtol=0,atol=0)
        for gap in range(1,plan["gap"]+1):
            errors.extend(hidden_errors(b,gap,aux["half"],enc))
        for k,x in dict(shape=shape,mask=b["time_mask"],**locations,**aux).items():
            if k not in features:
                features[k] = torch.zeros(len(ids),n,*x.shape[2:],dtype=x.dtype)
            features[k][i:i+len(items),:x.shape[1]] = x
    out = output_path(plan["output"])
    out.mkdir(parents=True,exist_ok=False)
    for k,v in features.items():
        torch.save(v,out/(k+".pt"))
    sources = [config, Path(__file__),ROOT/"src/features/location_controls.py",ROOT/plan["source"]]
    write_json(out/"index.json",dict(plan=plan,ids=ids,targets=labels,classes=data.classes,
        labels=data.labels,splits=splits,features=data.hashes,errors=errors,
        files={str(p.resolve().relative_to(ROOT)):sha(p) for p in sources},
        cache={k:sha(out/(k+".pt")) for k in features}))
    for k in plan["conditions"]:
        print(k, "changed hand frames",int(((features[k]-features["e6"]).abs().reshape(-1,15).amax(1)>1e-6).sum()))
    print("total frames",int(features["mask"].sum()),"filled",int(features["filled"].sum()))


if __name__=="__main__":
    main()

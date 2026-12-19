"""Verify development IDs and cache per-frame inputs shared by all temporal contrasts."""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_location_controls import read_json, run_key, read_config, output_path
from src.training.baseline import ProtocolData, build_model, setup, tensors
from src.training.final_protocol import load_freeze
from src.training.sanity import sha, write_json
from src.features.location_controls import activity_masks

PLAN = ROOT/"configs/temporal_regions_v2.yaml"


def windows(mask, height):
    if (height & ~mask).any() or not height.any(1).all():
        raise ValueError("Empty or padded activity interval")
    t = torch.arange(mask.size(1))[None]
    start = (mask.sum(1)-height.sum(1))//2
    center = (t>=start[:,None]) & (t<(start+height.sum(1))[:,None])
    pre = mask & (height.cumsum(1)==0)
    post = mask & (height.flip(1).cumsum(1).flip(1)==0)
    if not torch.equal(pre|height|post,mask) or not torch.equal(center.sum(1),height.sum(1)):
        raise ValueError("Discontiguous or unmatched interval")
    return dict(full=mask,center=center,height=height,pre=pre,post=post)


def gate(z, keep, stop):
    return torch.where(keep[...,None],z,z.detach() if stop else 0.)


def prepare(path):
    load_freeze()
    plan = read_config(path)
    root = output_path(plan["output"])
    cache = ROOT/plan["controls"]
    meta = read_json(cache/"index.json")
    source = read_json(ROOT/plan["source"])
    base = read_config(ROOT/source[run_key("e6",0,1)]["config"])
    setup(base)
    data = ProtocolData(base)
    if meta["features"]!=data.hashes or data.classes!=meta["classes"] or plan["center_rounding"]!="floor":
        raise ValueError("Mismatched feature provenance")
    for k in ("key","shape","e6","time","mask"):
        if sha(cache/(k+".pt"))!=meta["cache"][k]:
            raise ValueError("Corrupted prior cache")
    samples = {}
    for fold in plan["folds"]:
        split = meta["splits"][str(fold)]
        people = set(data.protocol["roles"]["test"])
        for role,n in (("train",6),("val",2)):
            batch,info = data.samples(fold,role)
            if (len(info["signers"])!=n or people.intersection(info["signers"])
                or info!=split[role]["info"] or len(batch)!=n*200
                or [x["sample_id"] for x in batch]!=split[role]["ids"]):
                raise ValueError("Split changed or signer leakage")
            people.update(info["signers"])
            if role=="val":
                samples.update({s["sample_id"]:s for s in batch})
    if sorted(samples)!=meta["ids"] or len(samples)!=1600:
        raise ValueError("Missing validation samples")
    raw = tensors([samples[k] for k in meta["ids"]])
    def cached(k):
        return torch.load(cache/(k+".pt"),weights_only=True,mmap=True)
    mask = raw["time_mask"]
    torch.testing.assert_close(mask,cached("mask"))
    ws = windows(mask,cached("key"))
    model = build_model(base,data.classes)[0]
    shape, fixed = cached("shape"), cached("e6")
    with torch.no_grad():
        for i in range(0,len(mask),32):
            part = slice(i,i+32)
            b = {k:v[part] for k,v in raw.items()}
            x = model.encoder(b)
            torch.testing.assert_close(x,torch.cat((shape[part],fixed[part]),-1),rtol=0,atol=0)
            _,key,_ = activity_masks(b,model.encoder.geometry(b),meta["plan"]["height_h"],meta["plan"]["min_frames"])
            torch.testing.assert_close(key,ws["height"][part])
    torch.testing.assert_close(gate(fixed,ws["height"],False),cached("time"),rtol=0,atol=0)
    if not np.array_equal(raw["target"].numpy(),[meta["targets"][s] for s in meta["ids"]]):
        raise ValueError("Inconsistent targets")
    root.mkdir(parents=True,exist_ok=False)
    torch.save(dict(raw=raw,windows=ws),root/"inputs.pt")
    write_json(root/"index.json",dict(plan=plan,meta=sha(cache/"index.json"),source=sha(ROOT/plan["source"]),
        cache=sha(root/"inputs.pt"),frames={k:int(v.sum()) for k,v in ws.items()},
        same=int((ws["height"]==ws["center"]).all(1).sum()),
        fallback=int((ws["height"]==mask).all(1).sum()),scripts={k:sha(ROOT/k) for k in
        ("scripts/temporal_inputs.py","scripts/train_temporal_regions.py","src/features/location_controls.py")}))
    print("Verified inputs for",len(mask),"clips",flush=True)


class Study:
    def __init__(self,root):
        self.root = root
        self.record = read_json(root/"index.json")
        self.plan = self.record["plan"]
        cache = ROOT/self.plan["controls"]
        self.meta = read_json(cache/"index.json")
        self.source = read_json(ROOT/self.plan["source"])
        self.index = {v:i for i,v in enumerate(self.meta["ids"])}
        d = torch.load(root/"inputs.pt",weights_only=True,mmap=True)
        self.raw,self.windows = d["raw"],d["windows"]
        self.shape,self.fixed = (torch.load(cache/(k+".pt"),weights_only=True,mmap=True) for k in ("shape","e6"))

    def split(self,fold,role):
        if role not in ("train","val"):
            raise ValueError("Development only")
        return np.array([self.index[i] for i in self.meta["splits"][str(fold)][role]["ids"]])

    def model(self,method,seed,fold):
        entry = self.source[run_key(method,seed,fold)]
        cfg = read_config(ROOT/entry["config"])
        setup(cfg)
        if (cfg["fold"]!=fold or cfg["training"]["seed"]!=seed or cfg["augmentation"]["enabled"]
            or cfg["training"]["epochs"]!=self.plan["epoch"] or sha(ROOT/entry["config"])!=entry["config_sha256"]):
            raise ValueError("Unexpected M6 configuration")
        return build_model(cfg,self.meta["classes"])[0],cfg,entry

    def batch(self,ids,window):
        mask = self.raw["time_mask"][ids]
        end = int(mask.sum(1).max())
        b = {k:v[ids,:end] for k,v in self.raw.items() if k!="target"}
        b["target"] = self.raw["target"][ids]
        b["shape"] = self.shape[ids,:end]
        b["fixed"] = self.fixed[ids,:end]
        b["keep"] = self.windows["height" if window=="stop" else window][ids,:end]
        return b


def position(model,b):
    if hasattr(model.encoder,"regularizers"):
        return model.encoder.region_vectors(b).flatten(2)
    return b["fixed"]


def forward(model,b,window):
    z = gate(position(model,b),b["keep"],window=="stop")
    return model.backbone(torch.cat((b["shape"],z),-1),b["time_mask"])

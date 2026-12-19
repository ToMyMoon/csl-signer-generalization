"""Auxiliary 200-word position-only retrieval. No trained network or test IDs."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_location_controls import read_cache, save_rows
from scripts.prepare_location_controls import PLAN, read_config, read_json, output_path, write_json
from src.training.sanity import metrics


def describe(x,mask):
    lengths = mask.sum(1)
    bucket = np.arange(mask.shape[1])[None]*3//lengths[:,None]
    result = []
    for k in range(3):
        selected = mask & (bucket==k)
        if np.any(selected.sum(1)==0):
            raise ValueError("Empty time segment")
        result.append((x*selected[...,None]).sum(1,dtype=np.float64)/selected.sum(1,keepdims=True))
    return np.concatenate(result,1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    plan = read_config(parser.parse_args().config)
    root = output_path(plan["output"])
    meta = read_json(root/"index.json")
    mask = read_cache(root,"mask")
    labels = np.array([meta["targets"][s] for s in meta["ids"]])
    people = np.array([s.split("/")[0] for s in meta["ids"]])
    index = {s:i for i,s in enumerate(meta["ids"])}
    out = root/"retrieval"
    out.mkdir(exist_ok=False)
    rows = []
    torch.set_num_threads(1)
    for name in plan["conditions"]:
        x = describe(read_cache(root,name),mask)
        scores = np.full((len(x),len(meta["classes"])),np.nan,dtype=np.float32)
        for split in meta["splits"].values():
            train,val = (np.array([index[s] for s in split[k]["ids"]]) for k in ("train","val"))
            if (set(people[train])&set(people[val]) or
                    set(people)&{"Participant_06","Participant_07"} or np.isfinite(scores[val]).any()):
                raise ValueError("Invalid retrieval split")
            np.testing.assert_array_equal(np.bincount(labels[train]),np.full(200,6))
            centers = np.stack([x[train[labels[train]==k]].mean(0) for k in range(200)])
            scores[val] = -torch.cdist(torch.from_numpy(x[val]),torch.from_numpy(centers),
                                        compute_mode="donot_use_mm_for_euclid_dist").numpy()
        result = metrics(scores,labels,{"signer_id":people.tolist()},meta["classes"],meta["labels"])
        result["scope"] = "Development position-only nearest centroid retrieval"
        ties = int(((scores==scores.max(1,keepdims=True)).sum(1)>1).sum())
        rows.append(dict(method=name,top1=result["top1"],top5=result["top5"],ties=ties))
        write_json(out/(name+".json"),result)
        np.save(out/(name+".npy"),scores)
        print(rows[-1])
    save_rows(out/"summary.csv",rows)


if __name__=="__main__":
    main()

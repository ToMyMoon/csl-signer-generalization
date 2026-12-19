"""Evaluate learned geometries under their training window and a common full input."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_temporal_regions import (PLAN, Study, checked_root, jobs, key, load_weights,
                                            read_json, write_json, sha)
from scripts.temporal_inputs import position, gate
from scripts.analyze_region_diagnostics import distances, rank_stats, geometry_stats
from scripts.extract_region_diagnostics import geometry
from scripts.retrieve_location_controls import describe
from scripts.audit_location_controls import save_rows


def compare(study, descriptors, fold):
    labels = study.raw["target"].numpy()
    people = np.array([sid.split("/")[0] for sid in study.meta["ids"]])
    def ordered(role):
        ids = study.split(fold,role)
        idx = ids[np.lexsort((labels[ids],people[ids]))].reshape(-1,200)
        assert np.all(labels[idx] == np.arange(200)[None,:])
        assert np.all(people[idx] == people[idx[:,:1]])
        return descriptors[idx]
    train, val = ordered("train"), ordered("val")
    result = rank_stats(distances(np.repeat(val,len(train),axis=0),np.tile(train,(len(val),1,1))))
    assert result["n"] == 2400
    return result


@torch.inference_mode()
def extract(study, job):
    m,w,s,f = job
    folder = study.root/key(*job)
    record = read_json(folder/"result.json")
    assert tuple(record["job"]) == job
    model,cfg,entry = study.model(m,s,f)
    model.eval()
    load_weights(study,model,entry,job)
    shape = {} if m == "e6" else geometry(model.encoder)
    mask = study.windows["full"]
    x = torch.zeros_like(study.fixed)
    ids = np.arange(len(mask))
    bs = cfg["training"]["batch_size"]
    for offset in range(0,len(ids),bs):
        sub = ids[offset:offset+bs]
        b = study.batch(sub,w)
        z = position(model,b)
        x[sub,:z.size(1)] = z
    def score(v):
        return compare(study,describe(v.numpy(),mask.numpy()),f)
    common = score(x)
    effective = score(gate(x,study.windows[w],False)) if w in ("center","height") else common
    return dict(job=job,geometry=shape,common=common,effective=effective,
                code=sha(Path(__file__)),result=sha(folder/"result.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PLAN)
    parser.add_argument("--available", action="store_true", help="Only cache available trained runs")
    args = parser.parse_args()
    root,p = checked_root(args.config)
    study = Study(root)
    out = root/"geometry"
    out.mkdir(exist_ok=True)
    parameters = {}
    tables = defaultdict(list)
    for job in jobs(p):
        m,w,s,f = job
        name = m+"_"+w
        dest = out/(key(*job)+".json")
        result = root/key(*job)/"result.json"
        if args.available and not result.exists():
            continue
        if not dest.exists():
            write_json(dest,extract(study,job))
        record = read_json(dest)
        if record["code"] != sha(Path(__file__)) or record["result"] != sha(result):
            raise ValueError("Incompatible geometry record")
        if m != "e6":
            parameters.setdefault(name,[[] for _ in p["folds"]])[p["folds"].index(f)].append(record["geometry"])
        for view in ("common","effective"):
            tables["distances"].append(dict(method=name,seed=s,fold=f,view=view,**record[view]))
    print("Total geometries:", len(tables["distances"])//2)
    if args.available:
        return
    geometry_stats(parameters,tables)
    for table,rows in tables.items():
        save_rows(out/(table+".csv"),rows)


if __name__ == "__main__":
    main()

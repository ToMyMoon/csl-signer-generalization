"""Post-hoc position removal and bounded displacement stress tests on V2 validation."""
import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.extract_region_diagnostics import checked_model, read_json, run_key, data_for
from scripts.analyze_region_diagnostics import accuracy
from src.training.baseline import batches, read_config, output_path, setup
from src.training.final_protocol import load_freeze
from src.training.sanity import sha, write_json


def averages(arrays, m, seed):
    x = arrays[f"train_x_{m}_{0 if m == 'e6' else seed}"].reshape(-1,2,15)
    ok = arrays["train_x_e1_0"][:,126:].reshape(-1,2,21).any(-1)
    return torch.from_numpy(np.stack([x[ok[:,h],h].mean(0, dtype=np.float64) for h in (0,1)])).float()


def substitute(x, mean):
    # Do not change the local shape, missing-hand encoding or time padding.
    mask = x[...,126:168].unflatten(-1,(2,21)).bool().any(-1)
    original = x[...,168:].unflatten(-1,(2,15))
    return torch.cat((x[...,:168], torch.where(mask[...,None],mean,original).flatten(2)),dim=-1)


def scores(model, prepared, mean=None):
    result = []
    for b in prepared:
        x = model.encoder(b)
        if mean is not None:
            x = substitute(x, mean)
        result.append(model.backbone(x,b["time_mask"]))
    return torch.cat(result).numpy()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT/"configs/region_stress_v2.yaml")
    parser.add_argument("--input")
    args = parser.parse_args()
    start = time.perf_counter()
    cfg = read_config(args.config)
    plan = read_config(ROOT/cfg["base"])
    root = output_path(args.input or plan["output"])
    if sha(ROOT/cfg["base"]) != read_json(root/"extraction.json")["config"]:
        raise ValueError("Mismatched extraction")
    load_freeze()
    source = read_json(ROOT/plan["source"])
    with (root/"analysis/candidates.csv").open(encoding="utf-8-sig") as stream:
        pairs = list(csv.DictReader(stream))
    rows, matrices, predictions = [], {}, {}
    for fold in plan["folds"]:
        meta = read_json(root/f"fold{fold}.json")
        with np.load(root/f"fold{fold}.npz") as archive:
            arrays = dict(archive)
        setup(read_config(ROOT/source[run_key("e6",0,fold)]["config"]))
        data = data_for(read_config(ROOT/source[run_key("e6",0,fold)]["config"]))
        samples, _ = data.samples(fold,"val")
        prepared = list(batches(samples,32))
        order = arrays["val_order"]
        n = len(data.classes)
        truth = np.tile(np.arange(n),2)
        groups = {g:np.array([(data.classes.index(r["word"]), data.classes.index(r["other"]))
                             for r in pairs if int(r["fold"]) == fold and r["group"] == g]).T
                  for g in ("near","far")}
        for seed in plan["seeds"]:
            for m in cfg["methods"]:
                key = run_key(m,seed,fold)
                model, _ = checked_model(source[key],plan,key,meta["ids"])
                native = arrays[f"val_y_{m}_{m}_{seed}"]
                state = {k:v.clone() for k,v in model.encoder.named_parameters()}
                for factor in ["mean", *(cfg["factors"] if state else [1])]:
                    mean = averages(arrays,m,seed) if factor == "mean" else None
                    for name, param in model.encoder.named_parameters():
                        param.copy_(state[name]*(1 if factor == "mean" else factor))
                    z = scores(model,prepared,mean)[order]
                    if factor in (0,1):
                        enc = "e6" if factor == 0 else m
                        np.testing.assert_allclose(z, arrays[f"val_y_{m}_{enc}_{seed}"], atol=1e-5)
                    if not np.isfinite(z).all():
                        raise ValueError("Nonfinite intervention scores")
                    pred = z.argmax(1)
                    cond = f"{m}_{factor}"
                    predictions[f"{key}_{factor}"] = pred
                    if cond not in matrices:
                        matrices[cond] = np.zeros((n,n),int)
                    np.add.at(matrices[cond],(truth,pred),1)
                    for person, p in enumerate(meta["people"]["val"]):
                        part = slice(person*n,(person+1)*n)
                        x = z[part]
                        row = dict(fold=fold,seed=seed,signer=p,net=m,factor=factor,**accuracy(x),
                                   changed=(pred[part] != native[part].argmax(1)).mean())
                        for g,(a,b) in groups.items():
                            row[g] = ((x[a,a]>x[a,b])+.5*(x[a,a]==x[a,b])).mean()
                        rows.append(row)
        print("verified and stressed fold",fold,flush=True)
    out = root/"stress"
    out.mkdir(exist_ok=False)
    with (out/"stress.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(out/"confusion.npz",**matrices)
    np.savez_compressed(out/"predictions.npz",**predictions)
    write_json(out/"stress.json",dict(seconds=time.perf_counter()-start,script=sha(__file__),
                                    config=sha(args.config),conditions=cfg,rows=len(rows)))


if __name__ == "__main__":
    main()

"""Run the preregistered P05 main comparisons and three separate diagnoses."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_region_coverage import experiment_config
from scripts.cross_validate import run_one
from scripts.run_position_experiments import last_eval, pair_confusion, read_json
from scripts.summarize_baseline import describe, summarize
from src.features.learnable_regions import PAIRED, UNPAIRED
from src.features.representations import representation_for
from src.training.baseline import ProtocolData, output_path, read_config, tensors
from src.training.sanity import write_json


PLAN = ROOT / "configs/learnable_regions_v1.yaml"
REFERENCE = ROOT / "outputs/m4_regions_20261203"
M3 = ROOT / "outputs/m3_representations_20261203"
PAIRS = (("e7","e6"),("e8","e7"),("e8","e6"),("e7","e4_g4"),("e8","e4_g4"))
METHODS = {"e7":"e7_learnable_regions","e8":"e8_symmetric_regions"}


def make_config(method, *, prior=None, symmetry=None):
    plan = read_config(PLAN)
    cfg = experiment_config("e6_gruber_smooth")
    cfg["stage"] = plan["stage"]
    cfg["representation"]["name"] = METHODS[method]
    values = {k:plan[k] for k in ("offset_limit_h","axis_scale_limit","lambda_prior","lambda_sym")}
    values["lambda_sym"] = (0. if method == "e7" else plan["lambda_sym"]) if symmetry is None else symmetry
    if prior is not None:
        values["lambda_prior"] = prior
    cfg["representation"]["learnable"] = values
    return cfg


def initialization_check(data):
    """Compare complete fixed-training batches without running classification."""
    fixed = representation_for(experiment_config("e6_gruber_smooth")["representation"]).transform
    methods = [representation_for(make_config(key)["representation"]).transform for key in METHODS]
    samples, _ = data.samples(None,"train")
    with torch.inference_mode():
        for i in range(0,len(samples),32):
            batch=tensors(samples[i:i+32])
            expected=fixed(batch)
            if any(not torch.equal(encoder(batch),expected) for encoder in methods):
                raise RuntimeError("STOP: at zero, E7/E8 differ from E6")
    return len(samples)


def checkpoint_geometry(run, config):
    encoder = representation_for(config["representation"]).transform
    state = torch.load(ROOT/run["output_dir"]/"last.pt",weights_only=True,map_location="cpu")["model_state"]
    encoder.load_state_dict({k.removeprefix("encoder."):v for k,v in state.items() if k.startswith("encoder.")})
    with torch.no_grad():
        raw = {"single":encoder.single_raw.tolist(),"paired":encoder.paired_raw.tolist(),
               "arm":float(encoder.arm_log_raw),"other_hand":float(encoder.other_log_raw)}
        actual = {}
        for key,values in zip(UNPAIRED,encoder.bounded(encoder.single_raw).tolist()):
            actual[key] = {"single":values}
        for key,values in zip(PAIRED,encoder.bounded(encoder.paired_raw).tolist()):
            actual[key] = dict(zip(("image_left","image_right"),values))
        for key,value in (("arm",encoder.arm_log_raw),("other_hand",encoder.other_log_raw)):
            actual[key] = {"single":[float(encoder.log_limit*value.double().tanh())]}
        return dict(raw=raw, actual=actual)


def geometry_summary(runs, config):
    limits = config["representation"]["learnable"]
    log_limit = float(np.log(limits["axis_scale_limit"]))
    names = ("dx_h","dy_h","log_sw","log_sh")
    data = {}
    for region,sides in runs[0]["geometry"]["actual"].items():
        data[region] = {}
        for side in sides:
            rows = [r["geometry"]["actual"][region][side] for r in runs]
            cols = names if len(rows[0])==4 else ("log_scale",)
            caps = [limits["offset_limit_h"]]*2+[log_limit]*2 if len(cols)==4 else [log_limit]
            entry = {}
            for i,(field,cap) in enumerate(zip(cols,caps)):
                values=[r[i] for r in rows]
                entry[field]=dict(**describe(values),near_boundary=sum(abs(v)>.95*cap for v in values),
                                  maximum_fraction=max(map(abs,values))/cap)
            if len(cols)==4:
                entry["offset_norm_h"]=describe([float(np.linalg.norm(v[:2])) for v in rows])
            data[region][side]=entry
    symmetry={r:describe([float(np.linalg.norm(
        np.asarray(x["geometry"]["actual"][r]["image_left"])-x["geometry"]["actual"][r]["image_right"]))
                           for x in runs]) for r in PAIRED}
    return dict(regions=data,symmetry_gap=symmetry)


def main_summary(rows, data):
    last = [read_json(ROOT/r["last_metrics"]) for r in rows]
    best = [read_json(ROOT/r["metrics"]) for r in rows]
    result = summarize(last)
    for scope,cv in (("fixed_val",False),("cv",True)):
        result[scope]["location_pairs"]=pair_confusion([r for r in last if (r["fold"] is not None)==cv],data.labels)
    return dict(last=result,best=summarize(best),input_size=198,params=rows[0]["params"],geometry_parameters=62)


def pair_results(rows):
    lookup={(r["method"],r["seed"],r["fold"]):r for r in rows}
    out={}
    for left,right in PAIRS:
        out[f"{left}_minus_{right}"]={}
        for scope,folds in (("fixed_val",(None,)),("cv",(1,2,3,4))):
            scores={}
            for key in ("last_top1","last_top5"):
                diffs=[lookup[left,seed,fold][key]-lookup[right,seed,fold][key]
                       for seed in (0,1,2) for fold in folds]
                scores[key]=dict(**describe(diffs),positive=sum(v>0 for v in diffs))
            out[f"{left}_minus_{right}"][scope]=scores
    return out


def run_experiments(out):
    plan=read_config(PLAN)
    config=make_config("e7")
    torch.set_num_threads(config["training"]["num_threads"])
    data=ProtocolData(config)
    checked=initialization_check(data)
    print(f"Zero initialization bitwise equal on {checked} fixed-training sequences",flush=True)
    prior=read_json(REFERENCE/"runs.json")
    baseline=[r["last_top1"] for r in prior if r["method"]=="e6" and r["fold"] is not None]
    e6_mean=describe(baseline)["mean"]
    experiments = [("e7",config,True),("e8",make_config("e8"),True)]
    experiments += [(f"e8_sym_{x}",make_config("e8",symmetry=x),False) for x in plan["diagnostics"]["symmetry"]]
    experiments.append(("e7_no_prior",make_config("e7",prior=plan["diagnostics"]["no_prior"]),False))
    main, diagnostics, summaries, timings = [], {}, {}, []
    fields=["experiment","seed","fold","seconds","evaluation_seconds","last_evaluation_seconds","last_top1",
            "last_top5","output_dir"]
    with (out/"run_ledger.csv").open("x",encoding="utf-8-sig",newline="") as f:
        log=csv.DictWriter(f,fields,extrasaction="ignore")
        log.writeheader()
        for method,cfg,formal in experiments:
            rows=[]
            print(f"Starting {method}",flush=True)
            for seed in (0,1,2) if formal else (0,):
                for fold in (None,1,2,3,4) if formal else (1,2,3,4):
                    name="fixed_val" if fold is None else f"fold_{fold}"
                    run=last_eval(run_one(cfg,out/method/f"seed_{seed}"/name,data,fold=fold,seed=seed),50)
                    run.update(method=method,experiment=method,geometry=checkpoint_geometry(run,cfg))
                    rows.append(run)
                    log.writerow(run)
                    f.flush()
                    print(f"{method} seed={seed} {name} last Top-1 = {run['last_top1']:.2%}",flush=True)
            write_json(out/f"{method}_runs.json",rows)
            cv=[r for r in rows if r["fold"] is not None]
            geom=geometry_summary(cv,cfg)
            mean=describe([r["last_top1"] for r in cv])
            if formal:
                if e6_mean-mean["mean"]>.10:
                    raise RuntimeError(f"STOP: {method} is over ten points below E6")
                summaries[method]=dict(**main_summary(rows,data),geometry=geom)
                main.extend(rows)
            else:
                diagnostics[method]=dict(cv_top1=mean,cv_top5=describe([r["last_top5"] for r in cv]),geometry=geom)
            timings.extend(rows)
    references=read_json(M3/"runs.json")+prior
    result=dict(representations=summaries,paired_deltas=pair_results(references+main),
                diagnostics=diagnostics,initialization_verified_sequences=checked)
    write_json(out/"summary.json",result)
    write_json(out/"runs.json",timings)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",required=True)
    args=parser.parse_args()
    directory=output_path(args.output_dir)
    directory.mkdir(parents=True,exist_ok=True)
    run_experiments(directory)

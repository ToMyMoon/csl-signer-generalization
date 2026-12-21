"""Validate, train and independently replay the corrected 120 V2 development runs."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_step2_step3_boost as trainer
from scripts.train_temporal_regions import checked_root, PLAN
from scripts.temporal_inputs import read_json, read_config, write_json, output_path, sha
from src.features.fast_region_cache import FastRegionCache

SPLIT = ROOT / "data/splits/protocol_v1/V2/cv_groups.csv"
CONFIG = ROOT / "configs/route2_complete_v2.yaml"
CACHE_NAMES = ("base_region_cache", "interp_region_cache")
ENV = None


def provenance(config, plan):
    study, _ = checked_root(PLAN)
    assert study == ROOT / plan["temporal_study"]
    files = [config, SPLIT, Path(__file__), Path(trainer.__file__), study / "index.json",
             ROOT / "src/models/temporal_attention_gru.py", ROOT / "src/training/sanity.py",
             ROOT / "src/training/baseline.py"]
    files.extend(ROOT / f"src/features/{name}.py" for name in
                 ("motion_and_interpolation","fast_region_cache","representations",
                  "learnable_regions","gruber_regions"))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in files}


def validate(env):
    with SPLIT.open(encoding="utf-8-sig") as fp:
        rows = {r["sample_id"]:r for r in csv.DictReader(fp)}
    ids = env.meta["ids"]
    assert len(rows) == len(ids) == 1600 and set(ids) == set(rows)
    assert len(env.classes) == 200
    for i, sid in enumerate(ids):
        row = rows[sid]
        assert row["signer_id"] == sid.split("/")[0] and "/front/" in sid
        assert row["class_id"] == env.classes[int(env.target[i])]
        assert int(row["frames"]) == int(env.lengths[i])
    checks = {}
    for f in range(1,5):
        tr, val = env.split(f,"train"), env.split(f,"val")
        assert len(tr) == 1200 and len(val) == 400
        assert set(val) == {i for i,sid in enumerate(ids) if int(rows[sid]["validation_fold"]) == f}
        assert set(tr) == set(range(1600))-set(val)
        assert torch.all(torch.bincount(env.target[tr])==6) and torch.all(torch.bincount(env.target[val])==2)
        a,b = ({ids[i].split("/")[0] for i in part} for part in (tr,val))
        assert len(a)==6 and len(b)==2 and not a&b and not (a|b)&{"Participant_06","Participant_07"}
        checks[f] = dict(train=sorted(a),val=sorted(b))
    x = env.enriched_non_region
    assert torch.isfinite(x).all() and x.shape[-1]==328
    ok = x[...,312:314].bool()
    assert not x[...,306:310].unflatten(-1,(2,2))[~ok].count_nonzero()
    acc_ok = ok.clone()
    acc_ok[:,1:] &= ok[:,:-1]
    assert not x[...,314:318].unflatten(-1,(2,2))[~acc_ok].count_nonzero()
    e3, e4 = env.position_inputs["e3_body"], env.position_inputs["e4_grid"]
    assert e3.size(-1)==30 and e4.size(-1)==34 and not e3[...,6:].count_nonzero()
    assert torch.equal(e3[...,4:6],e4[...,-2:])
    assert torch.equal(e4[...,:32].reshape(*ok.shape,16).sum(-1),e4[...,-2:])
    assert torch.isfinite(e3).all() and not e3[~env.time_mask].count_nonzero()
    return checks


def prepare(config, plan, root, source):
    """Store tensor-only caches once. All worker processes map the same read-only data."""
    torch.set_num_threads(1)
    env = trainer.EnrichedStudyEnv(ROOT/plan["temporal_study"],True,plan["positions"])
    checks = validate(env)
    payload = vars(env).copy()
    for name in CACHE_NAMES:
        payload[name] = vars(payload[name])
    payload["splits"] = {k:torch.from_numpy(v) for k,v in env.splits.items()}
    cache = root/"shared.pt"
    if cache.exists():
        raise FileExistsError(cache)
    torch.save(payload, cache)
    write_json(root/"manifest.json",dict(source=source,plan=plan,splits=checks,cache=sha(cache),
               torch=str(torch.__version__),numpy=np.__version__,python=platform.python_version(),
               cpu=torch.backends.cpu.get_cpu_capability()))
    print("Verified all 4 splits, motion masks, E3/E4 channels and cache hashes",flush=True)


def init_worker(root):
    global ENV
    torch.set_num_threads(1)
    payload = torch.load(root/"shared.pt",map_location="cpu",weights_only=True,mmap=True)
    for name in CACHE_NAMES:
        cache = FastRegionCache.__new__(FastRegionCache)
        vars(cache).update(payload[name])
        payload[name] = cache
    payload["splits"] = {k:v.numpy() for k,v in payload["splits"].items()}
    ENV = trainer.EnrichedStudyEnv.__new__(trainer.EnrichedStudyEnv)
    vars(ENV).update(payload)


def run(config, root, job, mode, signature):
    name = trainer.job_key(*job)
    dest = root / ("smoke" if mode=="smoke" else "runs") / name
    if mode=="evaluate":
        cond,seed,fold = job
        spec = read_config(config)["conditions"][cond]
        model = trainer.build_condition_model(spec, len(ENV.classes),seed)
        state = torch.load(dest/"epoch50.pt",weights_only=True,map_location="cpu")
        assert state["epoch"]==50 and state["job"]==list(job)
        model.load_state_dict(state["model"])
        ids = ENV.split(fold,"val")
        _,acc,scores,_,_ = trainer.evaluate_model(ENV,model,spec,ids,32)
        np.testing.assert_array_equal(scores,np.load(dest/"scores.npy",allow_pickle=False))
        assert acc == read_json(dest/"result.json")["top1"]
        return name+" verified"
    tmp = dest.parent / ("partial_"+name+"_"+uuid4().hex[:8])
    trainer.run_single(config,job,mode,shared=ENV,destination=tmp)
    report = read_json(tmp/"result.json")
    assert report["job"]==list(job) and report["samples"]==(12 if mode=="smoke" else 400)
    files = {p.name:sha(p) for p in tmp.iterdir()}
    write_json(tmp/"checked.json",dict(signature=signature,files=files))
    tmp.rename(dest)
    return f"{name} {report['top1']:.4f} {report['seconds']:.1f}s"


def completed(path,signature):
    if not path.exists():
        return False
    meta = read_json(path/"checked.json")
    if meta["signature"]!=signature or any(sha(path/k)!=h for k,h in meta["files"].items()):
        raise ValueError(f"Changed run {path}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--mode",choices=["prepare","smoke","train","evaluate","all"],required=True)
    parser.add_argument("--workers",type=int)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    config = args.config.resolve()
    plan = read_config(config)
    root = output_path(plan["output"])
    root.mkdir(exist_ok=True,parents=True)
    source = provenance(config,plan)
    assert plan["epoch"]==50 and plan["seeds"]==[0,1,2] and plan["folds"]==[1,2,3,4]
    assert plan["batch_size"]==32 and len(plan["conditions"])==10
    if not (root/"manifest.json").exists():
        prepare(config,plan,root,source)
    manifest = read_json(root/"manifest.json")
    assert manifest["source"]==source and manifest["cache"]==sha(root/"shared.pt")
    assert manifest["torch"]==str(torch.__version__) and manifest["numpy"]==np.__version__
    signature = sha(root/"manifest.json")
    if args.mode=="prepare":
        return
    sanity = [(cond,0,1) for cond in plan["conditions"]]
    jobs = [(c,s,f) for s,f,c in product(plan["seeds"],plan["folds"],plan["conditions"])]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers or plan["workers"],
                             initializer=init_worker, initargs=(root,)) as pool:
        for mode in (["smoke","train"] if args.mode=="all" else [args.mode]):
            if mode!="smoke":
                assert all(completed(root/"smoke"/trainer.job_key(*j),signature) for j in sanity)
            all_jobs = sanity if mode=="smoke" else jobs
            folder = root/("smoke" if mode=="smoke" else "runs")
            pending = []
            for job in all_jobs:
                done = completed(folder/trainer.job_key(*job),signature)
                if mode=="evaluate" and not done:
                    raise ValueError(f"Missing {job}")
                if not done or mode=="evaluate":
                    pending.append(job)
            print(mode, "pending",len(pending),flush=True)
            tasks = [pool.submit(run,config,root,j,mode,signature) for j in pending]
            for i,future in enumerate(as_completed(tasks),len(all_jobs)-len(tasks)+1):
                print(f"{mode} {i}/{len(all_jobs)} {future.result()} total={time.perf_counter()-start:.1f}s",flush=True)


if __name__=="__main__":
    main()

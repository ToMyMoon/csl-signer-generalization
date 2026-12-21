"""Frozen V2 identity, body-layout and location-sensitive word diagnostics."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_route2_complete as suite
from scripts.route2_probe_tools import splits, probe, pool, rank_gain, layout, anchor_offsets, apply_offsets
from scripts.probe_development_signers import linear_probe
from scripts.temporal_inputs import Study, read_config, output_path, sha, write_json, read_json
from scripts.summarize_route2_complete import save, csv_rows
from src.features.motion_and_interpolation import interpolate_raw_batch
from src.features.fast_region_cache import FastRegionCache
from src.features.gruber_regions import GruberRegionEncoder

DEFAULT=ROOT/"configs/route2_identity_v2.yaml"
trainer=suite.trainer


def quality(raw):
    t=raw["time_mask"]
    n=t.sum(1)
    hands=raw["hand_mask"].all(-1)
    absent=((~hands)&t[...,None]).sum(1)/n[:,None]
    return torch.cat((n[:,None],absent),1).numpy()


def probe_rows(fold, cfg, settings, labels, null, groups, cov, records, nulls):
    def classify(method,seed,level,x,full=False):
        for split,g in enumerate(groups if full else groups[:1]):
            negatives=null if full and split==0 else null[:,:1]
            controls=[False,True] if full and split==0 else [False]
            for residual in controls:
                pred=probe(x,labels,negatives,g,settings["ridge"],cfg["rbf_ridge"],
                           quality=cov if residual else None,rbf=not residual)
                if split==0 and not residual and level in ("mean","pooled"):
                    original=linear_probe(x,labels,g,settings["ridge"])
                    assert pred["linear"][:,0].mean()==original["accuracy"]
                for model,correct in pred.items():
                    tag=model+"_resid" if residual else model
                    hit=correct[:,0]
                    records["probes"].append(dict(method=method,seed=seed,fold=fold,level=level,
                        split=split,probe=tag,accuracy=hit.mean(),shuffled=correct[:,1].mean(),
                        person_a=hit[labels==-1].mean(),person_b=hit[labels==1].mean(),
                        hits=int(hit.sum()),n=len(labels)))
                    if full and split==0 and not residual:
                        nulls[f"{method}__{seed}__{level}__{model}"]=correct[:,1:].mean(0)
    return classify


def pair_index(path,fold,classes):
    pairs=defaultdict(list)
    for r in csv_rows(path):
        if int(r["fold"])==fold:
            pairs[r["group"],r["word"]].append(classes.index(r["other"]))
    result={}
    for part in ("near","far"):
        arr=np.array([pairs[part,c] for c in classes])
        assert arr.shape==(200,3)
        result[part]=arr
    return result


def classify_words(scores,truth,cohort,peers,rec,job):
    top=np.argsort(-scores,axis=1,kind="stable")[:,:5]
    for name,mask in (("selected",cohort[truth]),("other",~cohort[truth])):
        rec["words"].append(dict(**job,subset=name,n=int(mask.sum()),
             hits=int((top[mask,0]==truth[mask]).sum()),
             hits5=int((top[mask]==truth[mask,None]).any(1).sum())))
    for side,indices in peers.items():
        alt=indices[truth]
        other=np.take_along_axis(scores,alt,axis=1)
        own=scores[np.arange(len(scores)),truth,None]
        rec["pairs"].append(dict(**job,group=side,compared=other.size,
            wins=int((own>other).sum()),ties=int((own==other).sum()),
            confused=int((top[:,:1]==alt).any(1).sum())))


def calibrate(raw,subjects,tr,va,group,cfg,records,fold):
    geom,width,valid=layout(raw,cfg["geometry"]["min_shoulder"])
    assert cfg["geometry"]["proportion_points"]==list(range(geom.shape[1]-1))
    offsets=anchor_offsets(geom,subjects,tr,va,group)
    local={k:v[va] for k,v in raw.items() if k!="target"}
    anchor=GruberRegionEncoder(smooth=True,softness=.1,epsilon=1e-8,palm_epsilon=1e-4)
    variants={}
    for mode,sign in (("align",1),("reverse",-1)):
        changed=apply_offsets(local,width[va],valid[va],offsets,sign)
        variants[mode]=FastRegionCache(changed,anchor)
    for p in sorted(set(subjects[va])):
        mask=subjects[va]==p
        records["geometry"].append(dict(fold=fold,signer=p,
            rms_shift=float(np.sqrt((offsets[mask]**2).sum(-1).mean())),
            observed=float((valid[va][mask].sum()/local["time_mask"][mask].sum()/11))))
    return variants,anchor,geom


def cohort_for(env,tr,subjects,cfg,records,fold):
    # Only six training signers participate in prototype construction and ranking.
    order=np.lexsort((env.target[tr].numpy(),subjects[tr]))
    grid=tr[order].reshape(6,200)
    assert np.array_equal(env.target[grid].numpy(),np.tile(np.arange(200),(6,1)))
    assert all(len(set(subjects[row]))==1 for row in grid)
    def block(x):
        ids=grid.ravel()
        return pool(x[ids],env.time_mask[ids],cfg["time_bins"]).reshape(6,200,-1)
    gain=rank_gain(block(env.enriched_non_region),block(env.position_inputs["e3_body"][...,:6]))
    chosen=np.zeros(200,dtype=bool)
    chosen[np.argsort(-gain,kind="stable")[:cfg["sensitive_count"]]]=True
    for i,c in enumerate(env.classes):
        records["cohort"].append(dict(fold=fold,word_id=c,gloss=env.labels[c],
                                         rank_gain=gain[i],selected=int(chosen[i])))
    return chosen


def run_model(env,root,plan,job,va,people,variants,anchor,analyze,cohort,pairs,records,cfg):
    method,seed,fold=job
    spec=plan["conditions"][method]
    folder=root/"runs"/trainer.job_key(*job)
    assert suite.completed(folder,sha(root/"manifest.json"))
    report=read_json(folder/"result.json")
    assert report["validation_signers"]==people and set(people).isdisjoint(report["train_signers"])
    assert report["validation_ids"]==[env.meta["ids"][i] for i in va]
    state=torch.load(folder/"epoch50.pt",map_location="cpu",weights_only=True)
    assert state["job"]==list(job) and state["epoch"]==50
    model=trainer.build_condition_model(spec,200,seed)
    model.load_state_dict(state["model"])
    model.eval()
    buffers=defaultdict(list)
    truth=env.target[va].numpy()
    def capture(_,args):
        buffers["pooled"].append(args[0].numpy())
    hook=model.backbone.classifier.register_forward_pre_hook(capture)
    def forward(mode,x,mask):
        buffers[mode].append(model.backbone(x,mask).numpy())
        buffers[mode+"_emb"].append(buffers["pooled"].pop())
    base_dim=328 if spec["features"]=="enriched_motion" else 168
    bs=plan["batch_size"]
    focus=method in cfg["principal"]
    for start in range(0,len(va),bs):
        indices=va[start:start+bs]
        x,t,_,_=trainer.assemble_input(env,model,spec,indices)
        forward("original",x,t)
        if spec["region"]!="none":
            pos=x[...,base_dim:]
            buffers["mean"].append(pool(pos,t,1))
            buffers["thirds"].append(pool(pos,t,cfg["time_bins"]))
        if focus:
            local=torch.arange(start,start+len(indices))
            if model.encoder is not None:
                reset=env.interp_e6[indices,:t.size(1)]
                forward("reset",torch.cat((x[...,:base_dim],reset),-1),t)
            for tag,cache in variants.items():
                pos=cache.region_vectors(model.encoder if model.encoder is not None else anchor,
                                         local,t.size(1)).flatten(2)
                forward(tag,torch.cat((x[...,:base_dim],pos),-1),t)
    hook.remove()
    data={k:np.concatenate(v) for k,v in buffers.items() if v}
    scores=data["original"]
    np.testing.assert_array_equal(scores,np.load(folder/"scores.npy",allow_pickle=False))
    meta=dict(method=method,seed=seed,fold=fold)
    classify_words(scores,truth,cohort,pairs,records,meta)
    analyze(method,seed,"pooled",data["original_emb"],full=focus)
    if "mean" in data:
        analyze(method,seed,"mean",data["mean"],full=focus)
        analyze(method,seed,"thirds",data["thirds"],full=focus)
    if "reset" in data:
        analyze(method,seed,"reset_pooled",data["reset_emb"],full=True)
    owner=np.array([k.split("/")[0] for k in report["validation_ids"]])
    for tag in ("original","align","reverse","reset"):
        if tag not in data:
            continue
        score=data[tag]
        top=np.argsort(-score,axis=1,kind="stable")[:,:5]
        pred=top[:,0]
        ref=scores.argmax(1)
        for who in people:
            mask=owner==who
            records["recognition"].append(dict(**meta,signer=who,mode=tag,
                n=int(mask.sum()),hits=int(((pred==truth)&mask).sum()),
                hits5=int((top[mask]==truth[mask,None]).any(1).sum()),
                flips=int(((ref!=pred)&mask).sum()),
                gained=int(((ref!=truth)&(pred==truth)&mask).sum()),
                lost=int(((ref==truth)&(pred!=truth)&mask).sum())))


@torch.inference_mode()
def run_fold(path,fold):
    torch.set_num_threads(1)
    cfg=read_config(path)
    settings=read_config(ROOT/cfg["reference"])["probe"]
    out=output_path(cfg["output"])/f"fold_{fold}"
    out.mkdir(exist_ok=False)
    root=ROOT/cfg["source"]
    plan=read_json(root/"manifest.json")["plan"]
    suite.init_worker(root)
    env=suite.ENV
    tr,va=env.split(fold,"train"),env.split(fold,"val")
    subjects=np.array([k.split("/")[0] for k in env.meta["ids"]])
    people,y,null,groups=splits([env.meta["ids"][i] for i in va],fold,cfg,settings)
    raw=Study(ROOT/plan["temporal_study"]).raw
    interp,_=interpolate_raw_batch(raw,max_gap=3)
    records=defaultdict(list)
    variants,anchor,geom=calibrate(interp,subjects,tr,va,groups[0],cfg,records,fold)
    cov=quality(raw)[va]
    nulls={}
    analyze=probe_rows(fold,cfg,settings,y,null,groups,cov,records,nulls)
    analyze("quality",-1,"control",cov)
    analyze("length",-1,"control",cov[:,:1])
    analyze("missing",-1,"control",cov[:,1:])
    analyze("face_layout",-1,"control",np.nan_to_num(geom[va]).reshape(len(va),-1))
    analyze("shape",-1,"control",pool(env.base_shape[va],env.time_mask[va],1))
    cohort=cohort_for(env,tr,subjects,cfg,records,fold)
    peers=pair_index(ROOT/cfg["pairs"],fold,env.classes)
    for method,seed in product(plan["conditions"],plan["seeds"]):
        run_model(env,root,plan,(method,seed,fold),va,people,variants,anchor,analyze,
                  cohort,peers,records,cfg)
        print(f"fold {fold} {method} seed {seed} checked",flush=True)
    for k,rows in records.items():
        save(out/(k+".csv"),rows)
    np.savez(out/"null.npz",**nulls)
    write_json(out/"done.json",dict(signers=people,samples=len(va),models=30,
        probe_words={env.meta["ids"][i].split("/")[-1]:int(g) for i,g in zip(va,groups[0])}))
    return fold


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=Path,default=DEFAULT)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if not __debug__:
        raise ValueError("Must run with assertions enabled")
    cfg=read_config(args.config)
    root=ROOT/cfg["source"]
    manifest=read_json(root/"manifest.json")
    assert suite.provenance(suite.CONFIG,manifest["plan"])==manifest["source"]
    assert sha(root/"shared.pt")==manifest["cache"]
    suite.init_worker(root)
    checks=suite.validate(suite.ENV)
    assert json.loads(json.dumps(checks))==manifest["splits"]
    out=output_path(cfg["output"])
    out.mkdir(exist_ok=False)
    write_json(out/"source.json",dict(config=cfg,sha256={Path(f).relative_to(ROOT).as_posix():sha(f)
        for f in [args.config.resolve(),Path(__file__),ROOT/"scripts/route2_probe_tools.py",
                  ROOT/"scripts/probe_development_signers.py",root/"manifest.json",ROOT/cfg["pairs"],
                  ROOT/cfg["reference"]]}))
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        tasks=[executor.submit(run_fold,args.config.resolve(),fold) for fold in range(1,5)]
        for task in tasks:
            print("Completed fold",task.result(),flush=True)


if __name__=="__main__":
    main()

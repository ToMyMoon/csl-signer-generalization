"""Window ablations and geometry-only gradient blocking, V2 development participants."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.temporal_inputs import (PLAN, Study, read_config, output_path, run_key, read_json,
                                     sha, write_json, forward, prepare, gate)
from src.training.baseline import build_formal_optimizer
from src.training.sanity import metrics


def key(m,w,s,f):
    return run_key(m+"_"+w,s,f)


def jobs(plan):
    for seed,fold in product(plan["seeds"],plan["folds"]):
        for m in plan["models"]:
            for w in (plan["windows"]+([plan["mechanism"]] if m!="e6" else [])):
                yield m,w,seed,fold


def replayed(p,m,w,seed):
    return w=="full" and m!="e6" and seed in p["trajectory_seeds"]


def reused(p,m,w,seed):
    return (w=="full" and not replayed(p,m,w,seed)) or (w=="height" and m=="e6")


def old_weights(study,entry,fold):
    if sha(ROOT/entry["checkpoint"])!=entry["checkpoint_sha256"]:
        raise ValueError("Old checkpoint changed")
    state = torch.load(ROOT/entry["checkpoint"],map_location="cpu",weights_only=True)
    info = study.meta["splits"][str(fold)]
    if (state["data"]["features"]!=study.meta["features"] or state["epoch"]!=study.plan["epoch"]
        or state["data"]["class_order"]!=study.meta["classes"] or state["fold"]!=fold
        or any(state["data"][r]!=info[r]["info"] for r in ("train","val"))):
        raise ValueError("Wrong source fold")
    return state["model_state"]


def load_weights(study,model,entry,job,epoch=50,smoke=False):
    m,w,s,f = job
    if epoch==0:
        return
    if w=="full" and epoch==study.plan["epoch"]:
        model.load_state_dict(old_weights(study,entry,f))
    elif m=="e6" and w=="height":
        source = ROOT/study.plan["controls"]/run_key("time",s,f)
        if sha(source/"last.pt")!=read_json(source/"result.json")["checkpoint"]:
            raise ValueError("Prior height checkpoint changed")
        state = torch.load(source/"last.pt",map_location="cpu",weights_only=True)
        if state["settings"]["fold"]!=f or state["settings"]["seed"]!=s or state["epoch"]!=epoch:
            raise ValueError("Wrong prior height run")
        model.backbone.load_state_dict(state["model"])
    else:
        folder = study.root/("sanity" if smoke else key(*job))
        state = torch.load(folder/f"epoch{epoch}.pt",map_location="cpu",weights_only=True)
        if state["job"]!=job or state["epoch"]!=epoch or state["index"]!=sha(study.root/"index.json"):
            raise ValueError("Checkpoint provenance differs")
        model.load_state_dict(state["model"])


@torch.no_grad()
def evaluate(model,study,ids,w,bs):
    model.eval()
    scores = []
    for i in range(0,len(ids),bs):
        b = study.batch(ids[i:i+bs],w)
        scores.append(forward(model,b,w))
    y = study.raw["target"][ids]
    z = torch.cat(scores)
    if not torch.isfinite(z).all():
        raise ValueError("Invalid scores")
    return float(F.cross_entropy(z,y)),float((z.argmax(1)==y).double().mean()),z.numpy()


def fit(study,model,cfg,job,folder,smoke):
    m,w,s,f = job
    t = cfg["training"]
    train,val = study.split(f,"train"),study.split(f,"val")
    if smoke:
        train,val = train[:12],val[:12]
    opt = build_formal_optimizer(model,cfg)
    rng = np.random.default_rng(s)
    bs = t["batch_size"]
    epochs = study.plan["sanity_steps"] if smoke else t["epochs"]
    init = evaluate(model,study,train,w,bs)[0]
    history = []
    for epoch in range(1,epochs+1):
        order = train[rng.permutation(len(train))]
        model.train()
        total,correct,max_norm = 0.,0,0.
        for start in range(0,len(order),bs):
            b = study.batch(order[start:start+bs],w)
            opt.zero_grad(set_to_none=True)
            z = forward(model,b,w)
            loss = F.cross_entropy(z,b["target"])
            if m!="e6":
                prior,symmetry = model.encoder.regularizers()
                loss = loss+prior+symmetry
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(),t["gradient_clip_norm"],error_if_nonfinite=True)
            max_norm = max(max_norm,float(norm))
            opt.step()
            total += float(loss.detach())*len(z)
            correct += int((z.detach().argmax(1)==b["target"]).sum())
        ce,acc,scores = evaluate(model,study,val,w,bs)
        history.append(dict(epoch=epoch,train_objective=total/len(train),train_top1=correct/len(train),
                            validation_ce=ce,validation_top1=acc,max_gradient=max_norm))
        if epoch==epochs or (replayed(study.plan,m,w,s) and epoch in study.plan["gradient_epochs"]):
            torch.save(dict(job=job,epoch=epoch,index=sha(study.root/"index.json"),
                            model=model.state_dict()),folder/f"epoch{epoch}.pt")
    final,acc,_ = evaluate(model,study,train,w,bs)
    if smoke and not final<init:
        raise ValueError("Sanity failure")
    write_json(folder/"training.json",dict(config=cfg,job=job,initial_ce=init,final_ce=final,
               final_train_top1=acc,history=history))
    return scores


CACHE = {}


def run(root,job,mode):
    start = time.perf_counter()
    if root not in CACHE:
        CACHE[root] = Study(root)
    study = CACHE[root]
    p = study.plan
    m,w,s,f = job
    smoke = mode=="smoke"
    folder = root/("sanity" if smoke else key(*job))
    result = folder/"result.json"
    if result.exists() and mode!="evaluate":
        return "existing "+folder.name
    model,cfg,entry = study.model(m,s,f)
    bs = cfg["training"]["batch_size"]
    if mode!="evaluate":
        folder.mkdir(exist_ok=False)
        if not reused(p,m,w,s):
            saved = fit(study,model,cfg,job,folder,smoke)
            model,_,_ = study.model(m,s,f)
            load_weights(study,model,entry,job,p["sanity_steps"] if smoke else p["epoch"],smoke=smoke)
        else:
            saved = None
            load_weights(study,model,entry,job)
    else:
        load_weights(study,model,entry,job)
        saved = np.load(folder/"scores.npy")
    if replayed(p,m,w,s):
        trained = torch.load(folder/f"epoch{p['epoch']}.pt",map_location="cpu",weights_only=True)
        if not all(torch.equal(v,trained["model"][k]) for k,v in model.state_dict().items()):
            raise ValueError("Replayed M6 parameters differ")
    val = study.split(f,"val")
    if smoke:
        val = val[:12]
    ce,acc,z = evaluate(model,study,val,w,bs)
    if saved is not None:
        np.testing.assert_array_equal(z,saved)
    ids = [study.meta["ids"][i] for i in val]
    if w=="full":
        original = read_json((ROOT/entry["last_metrics"]).parent/"predictions.json")
        if list(zip(ids,[study.meta["classes"][i] for i in z.argmax(1)]))!=[
                (r["sample_id"],r["predicted_class"]) for r in original]:
            raise ValueError("Failed M6 prediction check")
    if m=="e6" and w=="height":
        np.testing.assert_array_equal(z,np.load(ROOT/p["controls"]/run_key("time",s,f)/"scores.npy"))
    report = metrics(z,study.raw["target"][val].numpy(),dict(signer_id=[v.split("/")[0] for v in ids]),
                     study.meta["classes"],study.meta["labels"])
    elapsed = time.perf_counter()-start
    report.update(scope="Development only",job=job,ce=ce,seconds=elapsed,reused=reused(p,m,w,s),
                  replayed=replayed(p,m,w,s),source=entry["config"],epoch=p["sanity_steps"] if smoke else p["epoch"])
    if mode=="evaluate":
        if report["confusion_matrix"]!=read_json(result)["confusion_matrix"]:
            raise ValueError("Matrix mismatch")
    else:
        np.save(folder/"scores.npy",z)
        write_json(result,report)
    return f"{folder.name} {mode} {elapsed:.1f}s"


def checked_root(path):
    plan = read_config(path)
    root = output_path(plan["output"])
    info = read_json(root/"index.json")
    if (plan!=info["plan"] or sha(root/"inputs.pt")!=info["cache"] or
        info["meta"]!=sha(ROOT/plan["controls"]/"index.json") or info["source"]!=sha(ROOT/plan["source"])
        or any(sha(ROOT/k)!=digest for k,digest in info["scripts"].items())):
        raise ValueError("Source mismatch")
    for k in ("shape","e6"):
        cache = ROOT/plan["controls"]
        if sha(cache/(k+".pt"))!=read_json(cache/"index.json")["cache"][k]:
            raise ValueError("Old feature mismatch")
    return root,plan


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    parser.add_argument("--mode",choices=["prepare","smoke","train","evaluate"],required=True)
    parser.add_argument("--workers",type=int)
    args = parser.parse_args()
    if args.mode=="prepare":
        return prepare(args.config)
    root,p = checked_root(args.config)
    if args.mode=="smoke":
        print(run(root,("e8","stop",0,1),"smoke"))
        return
    if not (root/"sanity/result.json").exists():
        raise ValueError("Run smoke first")
    pending = list(jobs(p))
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers or p["workers"]) as pool:
        work = [pool.submit(run,root,j,args.mode) for j in pending]
        for n,future in enumerate(as_completed(work),1):
            print(n,len(work),future.result(),flush=True)
    print("Wall time",time.perf_counter()-start)


if __name__=="__main__":
    main()

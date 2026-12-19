"""Train and independently reload frozen-protocol GRUs on cached position variants."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.prepare_location_controls import PLAN, read_json, run_key
from src.training.baseline import build_model, build_formal_optimizer, setup, output_path, read_config
from src.training.sanity import sha, write_json, metrics


def batch(x, mask, target, idx):
    m = mask[idx]
    end = int(m.sum(1).max())
    return x[idx,:end],m[:,:end],target[idx]


@torch.no_grad()
def evaluate(model, tensors, order, size):
    model.eval()
    scores, labels = [], []
    for i in range(0,len(order),size):
        x,mask,y = batch(*tensors,order[i:i+size])
        scores.append(model(x,mask))
        labels.append(y)
    scores,labels = torch.cat(scores),torch.cat(labels)
    loss = float(F.cross_entropy(scores,labels))
    if not np.isfinite(loss):
        raise ValueError("Nonfinite loss")
    return loss, float((scores.argmax(1)==labels).double().mean()), scores.numpy(), labels.numpy()


def run(root, method, seed, fold, mode):
    start = time.perf_counter()
    meta = read_json(root/"index.json")
    plan = meta["plan"]
    base = read_json(ROOT/plan["source"])[run_key("e6",seed,fold)]
    cfg = read_config(ROOT/base["config"])
    setup(cfg)
    t = cfg["training"]
    if (cfg["augmentation"]["enabled"] or cfg["fold"]!=fold or t["seed"]!=seed or
            t["epochs"]!=plan["epoch"] or sha(ROOT/base["config"])!=base["config_sha256"]):
        raise ValueError("Protocol mismatch")
    for name in ("shape","mask",method):
        if sha(root/(name+".pt"))!=meta["cache"][name]:
            raise ValueError("Inputs changed")
    def load(k):
        return torch.load(root/(k+".pt"),weights_only=True,mmap=True)
    tensors = (torch.cat((load("shape"),load(method)),2),load("mask"),
               torch.tensor([meta["targets"][i] for i in meta["ids"]]))
    split = meta["splits"][str(fold)]
    index = {v:i for i,v in enumerate(meta["ids"])}
    train,val = (np.array([index[i] for i in split[r]["ids"]]) for r in ("train","val"))
    people = [{i.split("/")[0] for i in split[r]["ids"]} for r in ("train","val")]
    if (len(people[0])!=6 or len(people[1])!=2 or people[0]&people[1]
            or (people[0]|people[1])&{"Participant_06","Participant_07"}):
        raise ValueError("Overlapping or reserved signers")
    smoke = mode=="smoke"
    folder = root/("sanity" if smoke else run_key(method,seed,fold))
    out = folder/"result.json"
    if mode=="train" and out.exists():
        return "preserved "+folder.name
    model = build_model(cfg,meta["classes"])[0].backbone
    bs = t["batch_size"]
    state = folder/"last.pt"
    settings = dict(method=method,seed=seed,fold=fold,config=cfg,flags=plan["conditions"][method],
                    index=sha(root/"index.json"),script=sha(__file__))
    if mode!="evaluate":
        folder.mkdir(exist_ok=False)
        if smoke:
            train = train[:12]
        opt = build_formal_optimizer(model,cfg)
        rng = np.random.default_rng(seed)
        history = []
        init = evaluate(model,tensors,train,bs)[0]
        for epoch in range(1,(plan["sanity_steps"] if smoke else plan["epoch"])+1):
            model.train()
            order = train[rng.permutation(len(train))]
            losses,correct,gradient = 0.,0,0.
            for i in range(0,len(order),bs):
                x,mask,target = batch(*tensors,order[i:i+bs])
                opt.zero_grad(set_to_none=True)
                logits = model(x,mask)
                loss = F.cross_entropy(logits,target)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(),t["gradient_clip_norm"],error_if_nonfinite=True)
                opt.step()
                gradient = max(gradient,float(norm))
                losses += float(loss.detach())*len(x)
                correct += int((logits.detach().argmax(1)==target).sum())
            loss,acc,_,_ = evaluate(model,tensors,val if not smoke else train,bs)
            history.append(dict(epoch=epoch,train_ce=losses/len(order),train_top1=correct/len(order),
                                validation_ce=loss,validation_top1=acc,max_gradient=gradient))
        final = evaluate(model,tensors,train,bs)
        if smoke and final[0]>=init:
            raise ValueError("No sanity loss decrease")
        before = evaluate(model,tensors,val,bs)[2]
        torch.save(dict(settings=settings,epoch=epoch,model=model.state_dict()),state)
        write_json(folder/"training.json",dict(settings=settings,initial_ce=init,final_ce=final[0],
                   final_train_top1=final[1],history=history,seconds=time.perf_counter()-start))
    saved = torch.load(state,map_location="cpu",weights_only=True)
    if saved["settings"]!=settings or (not smoke and saved["epoch"]!=plan["epoch"]):
        raise ValueError("Wrong model or cache")
    model = build_model(cfg,meta["classes"])[0].backbone
    model.load_state_dict(saved["model"])
    loss,acc,scores,y = evaluate(model,tensors,val,bs)
    result = metrics(scores,y,dict(signer_id=[s.split("/")[0] for s in split["val"]["ids"]]),
                     meta["classes"],meta["labels"])
    result.update(scope="V2 signer-disjoint development only",method=method,fold=fold,seed=seed,
                  checkpoint=sha(state),epoch=saved["epoch"],ce=loss,seconds=time.perf_counter()-start)
    if method=="e6" and not smoke:
        old = torch.load(ROOT/base["checkpoint"],weights_only=True,map_location="cpu")
        if sha(ROOT/base["checkpoint"])!=base["checkpoint_sha256"]:
            raise ValueError("E6 checkpoint changed")
        result["identical_weights"] = all(torch.equal(v,old["model_state"]["backbone."+k])
                                          for k,v in model.state_dict().items())
        ref = read_json((ROOT/base["last_metrics"]).parent/"predictions.json")
        if list(zip(split["val"]["ids"],[meta["classes"][i] for i in scores.argmax(1)]))!=[
                (r["sample_id"],r["predicted_class"]) for r in ref]:
            raise ValueError("Failed E6 reproduction")
    if mode=="evaluate":
        np.testing.assert_array_equal(scores,np.load(folder/"scores.npy"))
        if result["confusion_matrix"]!=read_json(out)["confusion_matrix"]:
            raise ValueError("Independent evaluation differs")
    else:
        np.testing.assert_array_equal(scores,before)
        np.save(folder/"scores.npy",scores)
        write_json(out,result)
    return f"{folder.name} {mode} completed {time.perf_counter()-start:.1f}s"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    parser.add_argument("--mode",choices=("smoke","replay","train","evaluate"),required=True)
    parser.add_argument("--workers",type=int)
    args = parser.parse_args()
    plan = read_config(args.config)
    root = output_path(plan["output"])
    meta = read_json(root/"index.json")
    if plan!=meta["plan"] or any(sha(ROOT/k)!=v for k,v in meta["files"].items()):
        raise ValueError("Cache inputs changed")
    if args.mode=="smoke":
        print(run(root,"joint",0,1,"smoke"))
        return
    if not (root/"sanity/result.json").exists():
        raise ValueError("Run smoke check before full training")
    if args.mode=="replay":
        print(run(root,"e6",0,1,"train"))
        return
    if not (root/"e6_s0_f1/result.json").exists():
        raise ValueError("First replay E6")
    jobs = [(m,s,f) for s in plan["seeds"] for f in plan["folds"] for m in plan["conditions"]]
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers or plan["workers"]) as pool:
        tasks = [pool.submit(run,root,*job,args.mode) for job in jobs]
        for i,future in enumerate(as_completed(tasks),1):
            print(i,len(tasks),future.result(),flush=True)
    print("Wall seconds",time.perf_counter()-start)


if __name__=="__main__":
    main()

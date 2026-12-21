"""Match observed hand frames across encodings, dropping entire word pairs if necessary."""
from pathlib import Path
import sys
from itertools import product

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import run_route2_complete as suite
from scripts.route2_probe_tools import splits,probe
from scripts.temporal_inputs import read_config,read_json,sha
from scripts.summarize_route2_complete import save
from scripts.summarize_route2_identity import group_by,avg,total
from scripts.run_route2_identity import DEFAULT


def common_words(words, present):
    keep={w:True for w in set(words)}
    for k,ok in zip(words,present):
        keep[k] &= bool(ok)
    return np.array([keep[w] for w in words])


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cfg=read_config(DEFAULT)
    root=ROOT/cfg["source"]
    manifest=read_json(root/"manifest.json")
    assert sha(root/"shared.pt")==manifest["cache"]
    assert suite.provenance(suite.CONFIG,manifest["plan"])==manifest["source"]
    suite.init_worker(root)
    env=suite.ENV
    suite.validate(env)
    settings=read_config(ROOT/cfg["reference"])["probe"]
    results,shifts=[],[]
    for f in range(1,5):
        va=env.split(f,"val")
        ids=[env.meta["ids"][i] for i in va]
        words=[x.split("/")[-1] for x in ids]
        people,y,null,groups=splits(ids,f,cfg,settings)
        time=env.time_mask[va]
        pos=env.position_inputs["e3_body"][va]
        hand_ok=pos[...,4:6].bool()
        seq={"e3":pos[...,:4].unflatten(-1,(2,2)),
             "e4_g4":env.position_inputs["e4_grid"][va][...,:32].unflatten(-1,(2,16)),
             "e6":env.interp_e6[va].unflatten(-1,(2,15))}
        both=hand_ok.all(-1)&time
        for method,s in product(cfg["principal"][1:],range(3)):
            folder=root/"runs"/suite.trainer.job_key(method,s,f)
            assert suite.completed(folder,sha(root/"manifest.json"))
            state=torch.load(folder/"epoch50.pt",map_location="cpu",weights_only=True)
            model=suite.trainer.build_condition_model(manifest["plan"]["conditions"][method],200,s)
            model.load_state_dict(state["model"])
            x=env.interp_region_cache.region_vectors(model.encoder,va,time.shape[1])
            seq[f"{method[-2:]}_{s}"]=x
            diff=(x-seq["e6"]).abs().sum(-1)[hand_ok]
            shifts.append(dict(method=method,seed=s,fold=f,hands=len(diff),
                               mean_l1=diff.mean().item(),p95_l1=diff.quantile(.95).item()))
        for x in seq.values():
            both &= (x.abs().sum(-1)>0).all(-1)
        take=common_words(words,both.any(1).numpy())
        assert np.array_equal(take[y==1],take[y==-1])
        for tag,values in seq.items():
            for mode,mask,select in (("no_flag",time,np.ones(len(time),dtype=bool)),
                                    ("matched",both,take)):
                x=values.flatten(2)
                # The shared valid frames can be disjoint and need not start at t=0.
                use=mask[select]
                assert use.any(1).all()
                pooled=((x[select]*use[...,None]).sum(1)/use.sum(1,keepdim=True)).numpy()
                for j,groups_j in enumerate(groups):
                    stats=probe(pooled,y[select],null[select,:1],groups_j[select],settings["ridge"],cfg["rbf_ridge"])
                    for kind,decision in stats.items():
                        method,seed=(tag.split("_") if tag.startswith(("e7_","e8_")) else (tag,"fixed"))
                        results.append(dict(method=method,seed=seed,mode=mode,probe=kind,
                             fold=f,split=j,n=len(pooled),hits=decision[:,0].sum(),
                             accuracy=decision[:,0].mean(),shuffled=decision[:,1].mean()))
    summaries=[]
    for (m,mode,kind),rows in group_by(results,"method","mode","probe").items():
        first=[r for r in rows if not r["split"]]
        repeats=3 if m in ("e7","e8") else 1
        assert len(first)==4*repeats
        scores=[total(part,"hits")/total(part,"n") for part in group_by(rows,"split").values()]
        summaries.append(dict(method=m,mode=mode,probe=kind,
               clips=total(first,"n")//repeats,accuracy=total(first,"hits")/total(first,"n"),
               repeated_mean=np.mean(scores),low=min(scores),high=max(scores),
               **{f"fold{f}":avg([r for r in first if r["fold"]==f],"accuracy") for f in range(1,5)}))
    out=ROOT/"experiments/results/route2_identity"
    save(out/"common_mask_runs.csv",results)
    save(out/"common_mask.csv",summaries)
    save(out/"region_change.csv",shifts)
    for r in summaries:
        print(r["method"],r["mode"],r["probe"],r["clips"],*(round(100*r[k],3) for k in ("accuracy","repeated_mean")))


if __name__=="__main__":
    main()

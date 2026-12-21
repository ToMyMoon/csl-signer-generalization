"""Aggregate validation-only probe predictions with common word/signer/seed pairing."""
from pathlib import Path
import argparse
from collections import defaultdict
from itertools import product
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.summarize_route2_complete import save, csv_rows, sha, read, tally


def group_by(rows,*keys):
    out=defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def val(r,k):
    return float(r[k])


def avg(rows,k):
    return np.mean([val(r,k) for r in rows])


def total(rows,k):
    return sum(int(r[k]) for r in rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT/"outputs/route2_identity_v2")
    parser.add_argument("--output",type=Path,default=ROOT/"experiments/results/route2_identity")
    args=parser.parse_args()
    root=args.root
    source=read(root/"source.json")
    cfg=source["config"]
    assert all(sha(ROOT/k)==v for k,v in source["sha256"].items())
    old=read(ROOT/cfg["source"]/"manifest.json")
    methods=old["plan"]["conditions"]
    tables=defaultdict(list)
    null=defaultdict(list)
    for f in range(1,5):
        path=root/f"fold_{f}"
        info=read(path/"done.json")
        assert info["signers"]==old["splits"][str(f)]["val"] and len(info["probe_words"])==200
        with np.load(path/"null.npz",allow_pickle=False) as data:
            for k in data.files:
                m,s,layer,probe=k.split("__")
                null[m,layer,probe].append(data[k])
        for k in ("probes","cohort","words","pairs","geometry","recognition"):
            tables[k].extend(csv_rows(path/(k+".csv")))
    expected=set(product(methods,"012","1234"))
    for key in ("recognition","words","pairs"):
        assert set(group_by(tables[key],"method","seed","fold"))==expected
    probes=tables["probes"]
    first=[r for r in probes if r["split"]=="0"]
    index=group_by(first,"method","level","probe")
    for (m,layer,kind),rows in index.items():
        assert len(rows)==(12 if m in methods else 4)
        assert all(abs(val(r,"accuracy")-(val(r,"person_a")+val(r,"person_b"))*.5)<1e-8
                   and int(r["hits"])==round(val(r,"accuracy")*400) for r in rows)
        row=dict(method=m,level=layer,probe=kind,accuracy=avg(rows,"accuracy"),
                 shuffled=avg(rows,"shuffled"),hits=total(rows,"hits"),n=total(rows,"n"))
        for f in "1234":
            row["fold"+f]=avg([r for r in rows if r["fold"]==f],"accuracy")
        tables["identity"].append(row)
        if (m,layer,kind) in null:
            sims=np.mean(null[m,layer,kind],axis=0)
            assert np.isclose(sims[0],row["shuffled"])
            tables["permutation"].append(dict(method=m,level=layer,probe=kind,
                observed=row["accuracy"],null_mean=sims.mean(),q025=np.quantile(sims,.025),
                q975=np.quantile(sims,.975),permutations=len(sims),
                upper_tail=(1+sum(sims>=row["accuracy"]-1e-12))/(1+len(sims))))
    e6,e7,e8=cfg["principal"]
    for method,layer,other,ref in ([(a,l,b,l) for a,b in ((e7,e6),(e8,e6),(e8,e7))
                                   for l in ("pooled","mean","thirds")]+
                                  [(m,"pooled",m,"reset_pooled") for m in (e7,e8)]):
        for kind in ("linear","rbf","linear_resid"):
            def get(m,l):
                return {(r["split"],r["fold"],r["seed"]):val(r,"accuracy")
                        for r in probes if r["method"]==m and r["level"]==l and r["probe"]==kind}
            left,right=get(method,layer),get(other,ref)
            assert left.keys()==right.keys() and len(left)==(12 if kind=="linear_resid" else 60)
            diff=np.array([left[k]-right[k] for k in sorted(left)]).reshape(-1,4,3)*100
            row=dict(method=method,layer=layer,other=other,reference=ref,probe=kind,
                     primary_pp=diff[0].mean(),higher_equal_lower=tally(diff[0]),
                     fold_higher_equal_lower=tally(np.round(diff[0].mean(1),7)),
                     all_splits_pp=diff.mean(),split_min=diff.mean((1,2)).min(),
                     split_max=diff.mean((1,2)).max())
            for i,d in enumerate(diff[0].mean(1)):
                row[f"fold{i+1}_pp"]=d
            tables["probe_deltas"].append(row)
    lookup={r["condition"]:int(r["hits"]) for r in csv_rows(ROOT/"experiments/results/route2_complete/accuracy.csv")}
    for (m,mode),rows in group_by(tables["recognition"],"method","mode").items():
        assert len(rows)==24 and total(rows,"n")==4800
        correct=total(rows,"hits")
        assert correct-lookup[m]==total(rows,"gained")-total(rows,"lost")
        values=[]
        for (p,),part in sorted(group_by(rows,"signer").items()):
            assert len(part)==3
            values.append(total(part,"hits")/600)
            tables["by_person"].append(dict(method=m,mode=mode,signer=p,accuracy=values[-1],
                delta_pp=(total(part,"gained")-total(part,"lost"))/6))
        tables["effects"].append(dict(method=m,mode=mode,top1=correct/4800,
              top5=total(rows,"hits5")/4800,delta_pp=(correct-lookup[m])/48,
              flips=total(rows,"flips"),gained=total(rows,"gained"),lost=total(rows,"lost"),
              signer_sd_pp=np.std(values,ddof=0)*100,range_pp=np.ptp(values)*100))
    for (m,g),rows in group_by(tables["pairs"],"method","group").items():
        assert total(rows,"compared")==14400
        tables["pair_summary"].append(dict(method=m,group=g,wins=total(rows,"wins"),
              winrate=(total(rows,"wins")+.5*total(rows,"ties"))/14400,errors=total(rows,"confused")))
    for (m,subset),rows in group_by(tables["words"],"method","subset").items():
        n=total(rows,"n")
        assert n==(1200 if subset=="selected" else 3600)
        tables["word_summary"].append(dict(method=m,subset=subset,hits=total(rows,"hits"),n=n,
             top1=total(rows,"hits")/n,top5=total(rows,"hits5")/n))
    for m in methods:
        assert total([r for r in tables["words"] if r["method"]==m],"hits")==lookup[m]
    args.output.mkdir(parents=True,exist_ok=False)
    for k,rows in tables.items():
        save(args.output/(k+".csv"),rows)
    print("120 checkpoints. Matched 48,000 original recognition decisions. Files:",
          {k:len(v) for k,v in tables.items()})


if __name__=="__main__":
    main()

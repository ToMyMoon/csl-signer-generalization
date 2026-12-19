"""Paired contrasts on the 8-signer development set. All differences in percentage points."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_temporal_regions import PLAN, Study, checked_root, jobs, key, read_json, write_json, metrics
from scripts.audit_location_controls import save_rows


def contrasts():
    for m in ("e6","e7","e8"):
        for hi,lo in (("height","full"),("center","full"),("height","center")):
            yield f"{m}_{hi}-{lo}", {m+"_"+hi:1,m+"_"+lo:-1}
        if m == "e6":
            continue
        for w in ("full","center","height"):
            yield f"{m}-e6_{w}", {m+"_"+w:1, "e6_"+w:-1}
        for hi,lo in (("height","full"),("center","full"),("height","center")):
            yield f"{m}-e6_{hi}-{lo}", {m+"_"+hi:1, "e6_"+hi:-1, m+"_"+lo:-1, "e6_"+lo:1}
        yield f"{m}_stop-full", {m+"_stop":1,m+"_full":-1}


def reductions(delta,people,folds,signers):
    # One visit per clip per seed. Folds contain two equally sized signers.
    cells = np.stack([delta[:,folds==f].mean(1)*100 for f in np.unique(folds)],axis=1)
    d = dict(pp=cells.mean(),positive=int((cells>0).sum()),ties=int((cells==0).sum()),
             negative=int((cells<0).sum()))
    for name,values in (("seed",cells.mean(1)),("fold",cells.mean(0)),
                        ("signer",[100*delta[:,people==k].mean() for k in signers])):
        labels = signers if name=="signer" else range(int(name=="fold"),len(values)+int(name=="fold"))
        d.update({f"{name}_{k}":v for k,v in zip(labels,values)})
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    args = parser.parse_args()
    root,p = checked_root(args.config)
    study = Study(root)
    people = np.array([s.split("/")[0] for s in study.meta["ids"]])
    signers = np.unique(people)
    y = study.raw["target"].numpy()
    classes = study.meta["classes"]
    labels = study.meta["labels"]
    folds = np.zeros(len(people),dtype=int)
    for f in p["folds"]:
        ids = study.split(f,"val")
        assert not folds[ids].any()
        folds[ids] = f
    assert folds.all() and len(signers)==8 and not set(signers)&{"Participant_06","Participant_07"}
    arrays = {}
    tables = defaultdict(list)
    n = len(p["seeds"])
    sums = defaultdict(lambda:np.zeros((len(classes),len(classes)),dtype=int))
    for m,w,s,f in jobs(p):
        tag = m+"_"+w
        folder = root/key(m,w,s,f)
        r = read_json(folder/"result.json")
        assert r["epoch"]==p["epoch"] and r["job"]==[m,w,s,f]
        ids = study.split(f,"val")
        z = np.load(folder/"scores.npy")
        assert z.shape == (len(ids),len(classes)) and np.isfinite(z).all()
        arrays.setdefault(tag,np.full((n,len(y),len(classes)),np.nan,dtype=z.dtype))[p["seeds"].index(s),ids] = z
        sums[tag] += np.array(r["confusion_matrix"])
        tables["runs"].append(dict(method=tag,seed=s,fold=f,top1=r["top1"],top5=r["top5"],ce=r["ce"],
                                  seconds=r["seconds"],replayed=r["replayed"],reused=r["reused"]))
    out = root/"summary"
    out.mkdir(exist_ok=False)
    correct,top5 = {},{}
    for tag,z in arrays.items():
        assert np.isfinite(z).all()
        order = np.argsort(-z,axis=-1,kind="stable")
        correct[tag] = (order[:,:,0]==y).astype(int)
        top5[tag] = (order[:,:,:5]==y[None,:,None]).any(-1).astype(int)
        report = metrics(z.reshape(-1,len(classes)),np.tile(y,n),dict(signer_id=np.tile(people,n).tolist()),classes,labels)
        report["scope"] = "8 development signers, 3 seeds combined"
        np.testing.assert_array_equal(report["confusion_matrix"],sums[tag])
        write_json(out/(tag+".json"),report)
        for field in ("per_class","per_signer"):
            tables[field].extend(dict(method=tag,**r) for r in report[field])
        d = dict(method=tag,top1=report["top1"],top5=report["top5"],sd=correct[tag].mean(1).std(ddof=1))
        d.update({f"seed{s}":a for s,a in zip(p["seeds"],correct[tag].mean(1))})
        tables["accuracy"].append(d)
        print(tag,*(round(100*x,3) for x in list(d.values())[1:]))
    for name,terms in contrasts():
        delta = sum(correct[k]*v for k,v in terms.items())
        change5 = sum(top5[k]*v for k,v in terms.items())
        row = dict(contrast=name,**reductions(delta,people,folds,signers),top5_pp=100*change5.mean(),
                   gains=int((delta>0).sum()) if len(terms)==2 else "",
                   losses=int((delta<0).sum()) if len(terms)==2 else "")
        tables["contrasts"].append(row)
        for i,c in enumerate(classes):
            tables["word_contrasts"].append(dict(contrast=name,class_id=c,word=labels[c],
                                                 net=int(delta[:,y==i].sum()),pp=100*delta[:,y==i].mean()))
        for s,a in zip(p["seeds"],delta):
            for f in p["folds"]:
                tables["paired"].append(dict(contrast=name,seed=s,fold=f,pp=100*a[folds==f].mean()))
        print(name,round(row["pp"],3), row["positive"],row["ties"],row["negative"])
    for table,rows in tables.items():
        save_rows(out/(table+".csv"),rows)


if __name__=="__main__":
    main()

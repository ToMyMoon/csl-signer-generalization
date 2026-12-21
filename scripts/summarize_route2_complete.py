"""Reconstruct all matched quantities using the score files and the original CV manifest."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FULL = "s7_full_"
OLD = "s7_base_"
MOTION = "s7_motion_stdgru_e8"
CONTRASTS = [
    (FULL+"e7",FULL+"e6"), (FULL+"e8",FULL+"e7"), (FULL+"e8",FULL+"e6"),
    *[(FULL+m,FULL+"noregion") for m in ("e3","e4_g4","e6","e7","e8")],
    *[(FULL+m,FULL+p) for m in ("e6","e7","e8") for p in ("e3","e4_g4")],
    (FULL+"e4_g4",FULL+"e3"),
    *[(FULL+m,OLD+m) for m in ("e6","e7","e8")],
    *[(OLD+m,m+"_full") for m in ("e6","e7","e8")],
    (MOTION,"e8_full"), (FULL+"e8",MOTION), (FULL+"e7","e7_full"),
    (OLD+"e7",OLD+"e6"),(OLD+"e8",OLD+"e7"),
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(dest, rows):
    with dest.open("x",encoding="utf-8-sig",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tally(delta):
    return "/".join(str(np.count_nonzero(s)) for s in (delta>0,delta==0,delta<0))


def audit_run(path, c, seed, fold, meta, rows, signature):
    job = f"{c}_s{seed}_f{fold}"
    if signature:
        marker = read(path/"checked.json")
        assert marker["signature"] == signature
        assert all(sha(path/k)==h for k,h in marker["files"].items())
        hist = read(path/"training.json")
        assert hist["job"] == [c,seed,fold]
        assert [r["epoch"] for r in hist["history"]]==[1,10,20,30,40,50]
        assert hist["initial_ce"]>hist["final_ce"]
        assert all(np.isfinite(list(r.values())).all() for r in hist["history"])
    result = read(path/"result.json")
    ids = meta["splits"][str(fold)]["val"]["ids"]
    classes = meta["classes"]
    assert result["class_order"] == classes and result["epoch"]==50
    assert len(ids)==len(set(ids))==400 and all(int(rows[sid]["validation_fold"])==fold for sid in ids)
    if signature:
        assert result["job"] == [c,seed,fold] and result["validation_ids"]==ids
        assert set(result["validation_signers"])=={rows[sid]["signer_id"] for sid in ids}
        assert not set(result["validation_signers"])&set(result["train_signers"])
        assert hist["history"][-1]["val_top1"]==result["top1"]
    else:
        assert result["job"]==[c.split("_")[0],"full",seed,fold]
    scores = np.load(path/"scores.npy",allow_pickle=False)
    assert scores.shape==(400,200) and np.isfinite(scores).all()
    y = np.array([classes.index(rows[sid]["class_id"]) for sid in ids])
    rank = np.argsort(-scores,axis=1,kind="stable")[:,:5]
    top1 = (rank[:,0]==y)
    top5 = (rank==y[:,None]).any(axis=1)
    assert top1.mean()==result["top1"] and top5.mean()==result["top5"]
    confusion = np.zeros((200,200),dtype=np.int64)
    np.add.at(confusion,(y,rank[:,0]),1)
    np.testing.assert_array_equal(confusion,result["confusion_matrix"])
    for rec in result["per_signer"]:
        selector = np.array([rows[i]["signer_id"]==rec["signer_id"] for i in ids])
        assert selector.sum()==200 and top1[selector].mean()==rec["top1"]
    for k,rec in enumerate(result["per_class"]):
        assert rec["class_id"]==classes[k] and top1[y==k].mean()==rec["top1"]
    info = dict(job=job,condition=c,seed=seed,fold=fold,hits=int(top1.sum()),top1=top1.mean(),
                top5=top5.mean(),ce=result["ce"],seconds=result["seconds"],
                parameters=result.get("parameters",""),attention=result.get("stroke_attention_mass",""),
                asymmetry=result.get("mean_paired_asymmetry_l2",""),
                train_epoch50=hist["history"][-1]["train_top1"] if signature else "",
                scores_sha256=sha(path/"scores.npy"))
    return ids,top1,top5,confusion,info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=ROOT/"outputs/route2_complete_v2")
    parser.add_argument("--output",type=Path,default=ROOT/"experiments/results/route2_complete")
    parser.add_argument("--check-available",action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O for full validation")
    root = args.root
    signature = sha(root/"manifest.json")
    manifest = read(root/"manifest.json")
    plan = manifest["plan"]
    assert all(sha(ROOT/k)==digest for k,digest in manifest["source"].items())
    ts = ROOT/plan["temporal_study"]
    index = read(ts/"index.json")
    meta = read(ROOT/index["plan"]["controls"]/"index.json")
    rows = {r["sample_id"]:r for r in csv_rows(ROOT/"data/splits/protocol_v1/V2/cv_groups.csv")}
    ids = meta["ids"]
    classes,labels = meta["classes"],meta["labels"]
    idx = {sid:i for i,sid in enumerate(ids)}
    assert len(rows)==len(idx)==1600 and set(rows)==set(ids)
    people = np.array([rows[sid]["signer_id"] for sid in ids])
    signers = sorted(set(people.tolist()))
    assert len(signers)==8 and not set(signers)&{"Participant_06","Participant_07"}
    y = np.array([classes.index(rows[sid]["class_id"]) for sid in ids])
    tables = defaultdict(list)
    predictions = {}
    historical = ["e6_full","e7_full","e8_full"]
    for c in [*plan["conditions"], *historical]:
        correct,recall = (np.full((3,len(ids)),-1,dtype=np.int16) for _ in range(2))
        matrix = np.zeros((200,200),dtype=np.int64)
        runs = []
        for seed,fold in product(plan["seeds"],plan["folds"]):
            old = c in historical
            folder = (ts if old else root/"runs") / f"{c}_s{seed}_f{fold}"
            if args.check_available and not folder.exists():
                continue
            members,hit,k5,conf,info = audit_run(folder,c,seed,fold,meta,rows,None if old else signature)
            indices = [idx[i] for i in members]
            assert (correct[seed,indices]==-1).all()
            correct[seed,indices],recall[seed,indices] = hit,k5
            matrix += conf
            runs.append(info)
            tables["historical" if old else "runs"].append(info)
        if len(runs)!=12:
            assert args.check_available
            continue
        assert (correct>=0).all() and (recall>=0).all()
        assert matrix.trace()==correct.sum() and matrix.sum()==4800
        seed_means=correct.mean(1)
        predictions[c]=correct
        row = dict(condition=c,historical=int(old),hits=int(correct.sum()),top1=correct.mean(),
                   top5=recall.mean(),sd=seed_means.std(ddof=1),top5_sd=recall.mean(1).std(ddof=1),
                   seed0=seed_means[0],seed1=seed_means[1],seed2=seed_means[2],
                   parameters=runs[0]["parameters"],
                   attention=np.mean([r["attention"] for r in runs]) if not old else "")
        tables["accuracy"].append(row)
        print(c, int(correct.sum()), round(100*row["top1"],3),round(100*row["top5"],3),flush=True)
        for signer in signers:
            mask=people==signer
            a=correct[:,mask]
            tables["per_signer"].append(dict(condition=c,signer=signer,hits=int(a.sum()),n=a.size,
                  top1=a.mean(),top5=recall[:,mask].mean()))
        for k,word in enumerate(classes):
            a=correct[:,y==k]
            tables["per_class"].append(dict(condition=c,class_id=word,word=labels[word],
                   hits=int(a.sum()),n=a.size,top1=a.mean(),top5=recall[:,y==k].mean()))
        for i,j in zip(*np.nonzero(matrix)):
            tables["confusion_sparse"].append(dict(condition=c,truth=classes[i],prediction=classes[j],
                count=matrix[i,j],truth_word=labels[classes[i]],pred_word=labels[classes[j]]))
    print("Matched against labels, full confusion matrices and signer tables:",len(tables["runs"]),"/ 120")
    if args.check_available:
        return
    assert len(tables["runs"])==120
    folds = np.array([int(rows[sid]["validation_fold"]) for sid in ids])
    for a,b in CONTRASTS:
        delta = predictions[a]-predictions[b]
        paired=np.stack([delta[:,folds==f].sum(1) for f in range(1,5)],axis=1)
        by_signer=np.array([delta[:,people==s].sum() for s in signers])
        by_class=np.array([delta[:,y==k].sum() for k in range(200)])
        tables["contrasts"].append(dict(a=a,b=b,delta_pp=delta.mean()*100,net=delta.sum(),
            changed_to_correct=(delta==1).sum(),changed_to_error=(delta==-1).sum(),
            wins_ties_losses=tally(paired),signers=tally(by_signer),classes=tally(by_class),
            **{f"seed{s}_pp":100*delta[s].mean() for s in range(3)}))
        for s,n in zip(signers,by_signer):
            tables["signer_deltas"].append(dict(a=a,b=b,signer=s,net=n,delta_pp=n/6))
    args.output.mkdir(exist_ok=False,parents=True)
    for key,table in tables.items():
        save(args.output/(key+".csv"),table)
    print("Complete",args.output)


if __name__=="__main__":
    main()

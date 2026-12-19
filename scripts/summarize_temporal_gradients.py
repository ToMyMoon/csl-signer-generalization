"""Compare the early and late contributions to the in-window geometry gradient."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_temporal_gradients import grid
from scripts.train_temporal_regions import PLAN, checked_root, key, read_json, sha, Study
from scripts.audit_location_controls import save_rows
from src.features.learnable_regions import PAIRED, UNPAIRED


def stats(v, count, floor):
    pre, inside, post = v.transpose(1,0,2)
    counts = dict(zip(("pre","inside","post"),count.T))
    counts["outside"] = counts["pre"]+counts["post"]
    counts["full"] = count.sum(1)
    phases = dict(pre=pre, inside=inside, post=post, outside=pre+post, full=v.sum(1))
    norms = {k:np.linalg.norm(x,axis=1) for k,x in phases.items()}
    result = dict(n=len(v))
    for k,g in phases.items():
        # Density of net gradients, not the mean norm of individual frame gradients.
        result[k+"_norm"] = norms[k].mean()
        result[k+"_density"] = norms[k].sum()/counts[k].sum()
        if k in ("pre","post","outside"):
            dot = (g*inside).sum(1)
            ok = (norms["inside"]>floor)&(norms[k]>floor)
            cos = dot[ok]/(norms["inside"][ok]*norms[k][ok])
            result[k+"_valid"] = int(ok.sum())
            result[k+"_cos"] = cos.mean() if len(cos) else np.nan
            result[k+"_conflict"] = (cos<0).mean() if len(cos) else np.nan
            energy = (inside**2).sum()
            result[k+"_projection"] = dot.sum()/energy if energy else np.nan
            result[k+"_norm_ratio"] = norms[k].sum()/norms["inside"].sum() if energy else np.nan
            result[k+"_opposing"] = np.minimum(dot,0).sum()/energy if energy else np.nan
    return result


def blocks():
    rect = list(UNPAIRED)+[r for r in PAIRED for _ in range(2)]
    face = [i for i,r in enumerate(rect) if r not in ("neck","chest","waist","shoulders")]
    cols = np.repeat(np.isin(np.arange(len(rect)),face),4)
    return dict(all=np.arange(62), face=np.flatnonzero(cols), torso=np.flatnonzero(~cols),
                arm_other=np.arange(60,62))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    parser.add_argument("--endpoints",action="store_true")
    args = parser.parse_args()
    root,p = checked_root(args.config)
    study = Study(root)
    out = root/"gradients"
    rows = []
    grouped = defaultdict(list)
    for m,s,f,ep in grid(p):
        if args.endpoints and ep not in (0,50):
            continue
        dest = out/(key(m,"full",s,f)+f"_ep{ep}")
        rec = read_json(dest.with_suffix(".json"))
        assert rec["parameters"] == ["single_raw","paired_raw","arm_log_raw","other_log_raw"]
        assert rec["job"] == [m,"full",s,f] and rec["epoch"] == ep
        assert sha(dest.with_suffix(".npz")) == rec["data"]
        assert rec["code"] == sha(ROOT/"scripts/audit_temporal_gradients.py")
        with np.load(dest.with_suffix(".npz")) as z:
            ids = z["ids"]
            np.testing.assert_array_equal(ids,study.split(f,"train"))
            v,c = z["vectors"], z["counts"]
            assert v.shape == (1200,3,62) and np.isfinite(v).all()
            np.testing.assert_array_equal(c,np.stack([study.windows[w][ids].sum(1).numpy()
                                                      for w in rec["phases"]],axis=1))
            start = np.arange(0,len(v),rec["batch_size"])
            size = np.diff(np.r_[start,len(v)])
            batch = np.add.reduceat(v,start,axis=0)/size[:,None,None]
            # Batch CE is averaged. Average frame counts as well for density.
            frames = np.add.reduceat(c,start,axis=0)/size[:,None]
            np.testing.assert_allclose(np.linalg.norm(batch.sum(1),axis=1),z["direct_norms"],
                                       atol=2e-5,rtol=1e-4)
            for unit,x,n in (("clip",v,c),("batch",batch,frames)):
                for block,indices in blocks().items():
                    values = x[:,:,indices]
                    if unit == "clip" and block != "all":
                        continue
                    rows.append(dict(model=m,seed=s,fold=f,epoch=ep,unit=unit,block=block,
                                     max_error=rec["max_error"],regularizer_norm=np.linalg.norm(z["reg"][indices]),
                                     **stats(values,n,p["norm_floor"])))
                    grouped[m,ep,unit,block].append((values,n))
    summary = []
    for (m,ep,unit,block),batches in grouped.items():
        x,n = (np.concatenate(items) for items in zip(*batches))
        row = dict(model=m,epoch=ep,unit=unit,block=block,checkpoints=len(batches),
                   **stats(x,n,p["norm_floor"]))
        summary.append(row)
        if block == "all":
            print(m,ep,unit,*(round(row["outside_"+k],5) for k in
                              ("norm_ratio","conflict","cos","projection","opposing")))
    print("Max absolute reconstruction error", max(r["max_error"] for r in rows))
    if not args.endpoints:
        save_rows(out/"by_checkpoint.csv",rows)
        save_rows(out/"summary.csv",summary)


if __name__ == "__main__":
    main()

"""Secondary diagnostic. Hold the original full-sequence GRU fixed and swap geometry."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_temporal_regions import (PLAN, Study, checked_root, jobs, key, load_weights,
                                            evaluate, metrics, write_json)
from scripts.audit_location_controls import save_rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    parser.add_argument("--available",action="store_true")
    args = parser.parse_args()
    root,p = checked_root(args.config)
    st = Study(root)
    out = root/"swaps"
    out.mkdir(exist_ok=True)
    for m,w,s,f in jobs(p):
        if m=="e6" or w!="full":
            continue
        group = (m,w,s,f)
        file = out/(key(*group)+".npz")
        if file.exists():
            continue
        windows = [*p["windows"],"stop"]
        if args.available and not all((root/key(m,a,s,f)/"result.json").exists() for a in windows):
            continue
        model,cfg,entry = st.model(m,s,f)
        load_weights(st,model,entry,group)
        val = st.split(f,"val")
        scores = {}
        for a in [*windows,"fixed"]:
            source,_,record = st.model(m,s,f)
            # Untrained geometry is exactly the fixed E6 starting point.
            if a!="fixed":
                load_weights(st,source,record,(m,a,s,f))
            model.encoder.load_state_dict(source.encoder.state_dict())
            scores[a] = evaluate(model,st,val,"full",cfg["training"]["batch_size"])[-1]
        np.testing.assert_array_equal(scores["full"],np.load(root/key(*group)/"scores.npy"))
        np.savez_compressed(file,ids=val,**scores)
    if args.available:
        print("Cached groups",len(list(out.glob("*.npz"))))
        return
    rows = []
    for m in ("e7","e8"):
        values = {k:[] for k in [*p["windows"],"stop","fixed"]}
        ids = []
        for s in p["seeds"]:
            for f in p["folds"]:
                with np.load(out/(key(m,"full",s,f)+".npz")) as z:
                    np.testing.assert_array_equal(z["ids"],st.split(f,"val"))
                    ids.extend(z["ids"])
                    for k in values:
                        values[k].append(z[k])
        y = st.raw["target"][ids].numpy()
        signer = dict(signer_id=[st.meta["ids"][i].split("/")[0] for i in ids])
        z = np.concatenate(values["full"])
        base = z.argmax(1)
        for k,scores in values.items():
            x = np.concatenate(scores)
            result = metrics(x,y,signer,st.meta["classes"],st.meta["labels"])
            result["scope"] = "Development, original full GRU, swapped geometry"
            pred = x.argmax(1)
            row = dict(backbone=m,geometry=k,top1=result["top1"],top5=result["top5"],
                       pp=100*((pred==y).mean()-(base==y).mean()),changed=int((pred!=base).sum()),
                       gains=int(((base!=y)&(pred==y)).sum()),losses=int(((base==y)&(pred!=y)).sum()))
            rows.append(row)
            write_json(out/(m+"_"+k+".json"),result)
            print(m,k,round(row["pp"],4),row["changed"],row["gains"],row["losses"])
    save_rows(out/"summary.csv",rows)


if __name__=="__main__":
    main()

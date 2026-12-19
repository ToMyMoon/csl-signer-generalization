"""Post hoc direct-change vs training-path differences, using unchanged validation IDs."""
from pathlib import Path
import argparse

import numpy as np

from audit_location_controls import read_cache, read_config, read_json, save_rows, output_path, PLAN
from prepare_location_controls import run_key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    plan = read_config(parser.parse_args().config)
    root = output_path(plan["output"])
    meta = read_json(root/"index.json")
    index = {v:i for i,v in enumerate(meta["ids"])}
    base = read_cache(root,"e6")
    rows = []
    for method in plan["conditions"]:
        if method=="e6":
            continue
        changed = (np.abs(base-read_cache(root,method))>1e-6).any((1,2))
        for fold in plan["folds"]:
            ids = meta["splits"][str(fold)]["val"]["ids"]
            chosen = changed[[index[k] for k in ids]]
            target = np.array([meta["targets"][k] for k in ids])
            for seed in plan["seeds"]:
                ref = np.load(root/run_key("e6",seed,fold)/"scores.npy").argmax(1)
                name = run_key(method,seed,fold)
                fit = np.load(root/name/"scores.npy").argmax(1)
                fixed = np.load(root/"frozen"/(name+".npy")).argmax(1)
                for group,mask in (("changed",chosen),("unchanged",~chosen)):
                    rows.append(dict(method=method,group=group,fold=fold,seed=seed,n=int(mask.sum()),
                          base=int(((ref==target)&mask).sum()),trained=int(((fit==target)&mask).sum()),
                          frozen=int(((fixed==target)&mask).sum()),flips=int(((fixed!=ref)&mask).sum())))
    save_rows(root/"report/subgroups.csv",rows)


if __name__=="__main__":
    main()

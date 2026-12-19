"""Apply one edit at a time to fixed E6 backbones, using their original validation fold."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_location_controls import PLAN, read_json, read_config, output_path, setup, build_model, evaluate
from scripts.prepare_location_controls import run_key, sha, write_json
from scripts.audit_location_controls import read_cache, save_rows
from src.training.sanity import metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    plan = read_config(parser.parse_args().config)
    root = output_path(plan["output"])
    meta = read_json(root/"index.json")
    source = read_json(ROOT/plan["source"])
    shape, mask = [torch.from_numpy(read_cache(root,k)) for k in ("shape","mask")]
    target = torch.tensor([meta["targets"][i] for i in meta["ids"]])
    index = {v:i for i,v in enumerate(meta["ids"])}
    out = root/"frozen"
    out.mkdir(exist_ok=False)
    results = []
    for fold in plan["folds"]:
        split = meta["splits"][str(fold)]
        ids = split["val"]["ids"]
        order = [index[i] for i in ids]
        people = [i.split("/")[0] for i in ids]
        if set(people) & (set(split["train"]["info"]["signers"])|{"Participant_06","Participant_07"}):
            raise ValueError("Invalid fold")
        for seed in plan["seeds"]:
            k = run_key("e6",seed,fold)
            entry = source[k]
            cfg = read_config(ROOT/entry["config"])
            setup(cfg)
            if sha(ROOT/entry["checkpoint"])!=entry["checkpoint_sha256"]:
                raise ValueError("Changed weights")
            state = torch.load(ROOT/entry["checkpoint"],map_location="cpu",weights_only=True)
            if state["epoch"]!=plan["epoch"] or state["fold"]!=fold or state["data"]["val"]!=split["val"]["info"]:
                raise ValueError("Wrong checkpoint")
            model = build_model(cfg,meta["classes"])[0]
            model.load_state_dict(state["model_state"])
            for m in plan["conditions"]:
                location = torch.from_numpy(read_cache(root,m)[order])
                x = torch.cat((shape[order],location),2)
                loss,acc,logits,y = evaluate(model.backbone,(x,mask[order],target[order]),
                                             np.arange(len(ids)),cfg["training"]["batch_size"])
                pred = logits.argmax(1)
                if m=="e6":
                    baseline = pred
                    ref = read_json((ROOT/entry["last_metrics"]).parent/"predictions.json")
                    if list(zip(ids,[meta["classes"][i] for i in pred]))!=[
                            (r["sample_id"],r["predicted_class"]) for r in ref]:
                        raise ValueError("Original predictions changed")
                values = metrics(logits,y,dict(signer_id=people),meta["classes"],meta["labels"])
                values["scope"] = "Frozen E6 validation only"
                name = run_key(m,seed,fold)
                write_json(out/(name+".json"),values)
                np.save(out/(name+".npy"),logits)
                results.append(dict(method=m,seed=seed,fold=fold,top1=acc,top5=values["top5"],ce=loss,
                    flips=int((pred!=baseline).sum()),rescued=int(((pred==y)&(baseline!=y)).sum()),
                    lost=int(((pred!=y)&(baseline==y)).sum())))
        print("checked fold",fold,flush=True)
    save_rows(out/"runs.csv",results)


if __name__=="__main__":
    main()

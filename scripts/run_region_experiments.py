"""Run P04 representations at the frozen V1 protocol and compare D9 results."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_region_coverage import experiment_config
from scripts.cross_validate import run_one
from scripts.run_position_experiments import last_eval, pair_confusion, read_json
from scripts.summarize_baseline import describe, summarize
from src.training.baseline import ProtocolData, output_path
from src.training.sanity import write_json


REFERENCE = ROOT / "outputs/m3_representations_20261203"
METHODS = {"e5":"e5_gruber_hard","e6":"e6_gruber_smooth"}
PAIRS = (("e5","e1"),("e5","e3"),("e5","e4_g4"),("e6","e5"),("e6","e3"))


def summary(rows,data):
    result = {}
    for method in METHODS:
        runs = [r for r in rows if r["method"]==method]
        last = [read_json(ROOT/r["last_metrics"]) for r in runs]
        best = [read_json(ROOT/r["metrics"]) for r in runs]
        report = summarize(last)
        for scope, is_cv in (("fixed_val",False),("cv",True)):
            selected = [ row for row in last if (row["fold"] is not None)==is_cv ]
            report[scope]["location_pairs"] = pair_confusion(selected,data.labels)
        result[method] = dict(last=report,best=summarize(best),input_size=198,params=runs[0]["params"],
                              training_seconds=sum(r["seconds"] for r in runs))
    return result


def differences(rows):
    indexed={(r["method"],r["seed"],r["fold"]):r for r in rows}
    all_diffs={}
    for a,b in PAIRS:
        d={}
        for scope,folds in (("fixed_val",(None,)),("cv",(1,2,3,4))):
            d[scope]={}
            for metric in ("top1","top5"):
                values=[indexed[a,seed,fold][f"last_{metric}"]-indexed[b,seed,fold][f"last_{metric}"]
                        for seed in (0,1,2) for fold in folds]
                d[scope][metric] = dict(**describe(values), positive=sum(z>0 for z in values))
        all_diffs[f"{a}_minus_{b}"]=d
    return all_diffs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args=parser.parse_args()
    out=output_path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    pilot=read_json(out/"face_pilot.json")
    if pilot["chosen_plan"]!="A" or pilot["projected_v2_seconds"]>7200:
        raise ValueError("Scheme A pilot prerequisite not satisfied")
    reference=read_json(REFERENCE/"runs.json")
    reference_scores=read_json(REFERENCE/"summary.json")["representations"]
    e1=reference_scores["e1"]["last"]["cv"]["across_seed_means"]["top1"]["mean"]
    data=ProtocolData(experiment_config(METHODS["e5"]))
    rows=[]
    with (out/"run_ledger.csv").open("x",encoding="utf-8-sig",newline="") as f:
        fields=["method","seed","fold","params","last_top1","last_top5","top1","top5","seconds",
                "evaluation_seconds","last_evaluation_seconds","output_dir"]
        writer=csv.DictWriter(f,fields,extrasaction="ignore")
        writer.writeheader()
        for method,name in METHODS.items():
            config=experiment_config(name)
            print(f"Starting {method}",flush=True)
            group=[]
            for seed in (0,1,2):
                for fold in (None,1,2,3,4):
                    directory=out/method/f"seed_{seed}"/("fixed_val" if fold is None else f"fold_{fold}")
                    r=last_eval(run_one(config,directory,data,fold=fold,seed=seed),50)
                    r.update(method=method,input_size=198)
                    print(f"{method}, seed {seed}, {fold or 'fixed val'}, epoch 50 Top-1 {r['last_top1']:.2%}",flush=True)
                    group.append(r)
                    rows.append(r)
                    writer.writerow(r)
                    f.flush()
            write_json(out/f"{method}_runs.json",group)
            average=describe([r["last_top1"] for r in group if r["fold"] is not None])["mean"]
            if e1-average>.10:
                raise RuntimeError(f"STOP: {method} CV Top-1 {average:.2%} is over 10pp below E1 {e1:.2%}")
    write_json(out/"runs.json",rows)
    write_json(out/"summary.json",dict(representations=summary(rows,data),paired_deltas=differences(reference+rows)))


if __name__ == "__main__":
    main()

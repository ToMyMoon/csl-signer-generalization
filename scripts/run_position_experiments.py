"""Run the frozen V1 position comparison and summarize the last and best checkpoints."""
import argparse
import csv
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_position_range import POSITION_CONFIG, audit, read_frozen_backbone
from scripts.cross_validate import run_one
from scripts.summarize_baseline import describe, summarize
from src.features.representations import representation_for
from src.training.baseline import ProtocolData, output_path, read_config
from src.training.sanity import sha, write_json


P02_DIR = ROOT / "outputs/m2_baseline_20261203/formal"
METHODS = ("e0", "e1", "e2", "e3", "e4_g4", "e4_g8")
PAIRS = (("你", "我"), ("脸", "头"), ("你", "鼻"), ("胸", "耳"))
SCORES = ("top1", "top5")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def method_config(frozen, plan, method):
    config = deepcopy(frozen)
    config["stage"] = plan["stage"]
    representation = dict(plan["representations"][method])
    if method != "e0":
        representation["palm_epsilon"] = plan["palm_epsilon"]
    if method in ("e3", "e4_g4", "e4_g8"):
        representation["shoulder_epsilon"] = plan["shoulder_epsilon"]
    if method in ("e4_g4", "e4_g8"):
        representation.update({axis: plan["grid"][axis] for axis in ("x_range", "y_range")})
    config["representation"] = representation
    return config


def last_eval(run, epochs):
    directory = ROOT / run["output_dir"]
    with (directory / "independent_last_eval.log").open("x", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/evaluate.py"), "--config", str(directory.with_suffix(".yaml")),
             "--checkpoint", str(directory / "last.pt"), "--split", "val",
             "--output-dir", str(directory / "evaluation_last")],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    path = directory / "evaluation_last/metrics.json"
    m = read_json(path)
    if m["epoch"] != epochs or m["split"] != "val" or m["vocabulary"] != "V1":
        raise ValueError("D9 requires the frozen last epoch on V1 validation data")
    run.update(last_metrics=path.relative_to(ROOT).as_posix(), last_top1=m["top1"], last_top5=m["top5"],
               last_evaluation_seconds=m["seconds"], last_epoch=m["epoch"])
    if run["final_train_top1"] <= run["initial_train_top1"]:
        raise RuntimeError(f"STOP: training Top-1 did not rise in {directory}")
    return run


def compare_e0(run, historical):
    before, after = (ROOT / r["output_dir"] for r in (historical, run))
    for relative in ("history.csv", "evaluation_val/predictions.json"):
        if (before / relative).read_bytes() != (after / relative).read_bytes():
            raise ValueError(f"E0 did not reproduce the P02 {relative} for {after}")


def paired_deltas(rows):
    indexed = {(r["method"], r["seed"], r["fold"]): r for r in rows}
    pairs = [(m, "e1") for m in METHODS if m != "e1"] + [("e3", "e2")]
    result = {}
    for left, right in pairs:
        result[f"{left}_minus_{right}"] = {}
        for scope, folds in (("fixed_val", (None,)), ("cv", (1, 2, 3, 4))):
            result[f"{left}_minus_{right}"][scope] = {}
            for m in SCORES:
                values = [indexed[left, seed, fold][f"last_{m}"] - indexed[right, seed, fold][f"last_{m}"]
                          for seed in (0, 1, 2) for fold in folds]
                result[f"{left}_minus_{right}"][scope][m] = dict(**describe(values),
                                                                positive=sum(v > 0 for v in values))
    return result


def pair_confusion(rows, labels):
    ids = sorted(labels)
    lookup = {label: [i for i, key in enumerate(ids) if labels[key] == label]
              for pair in PAIRS for label in pair}
    if any(len(indices) != 1 for indices in lookup.values()):
        raise ValueError("Requested comparison gloss is missing or ambiguous in V1")
    pairs = []
    for a, b in PAIRS:
        i, j = lookup[a][0], lookup[b][0]
        ab = sum(row["confusion_matrix"][i][j] for row in rows)
        ba = sum(row["confusion_matrix"][j][i] for row in rows)
        pairs.append(dict(a=labels[ids[i]], b=labels[ids[j]], a_id=ids[i], b_id=ids[j], a_as_b=ab, b_as_a=ba,
                          total=ab+ba, opportunities=sum(row["per_class"][i]["samples"] +
                                                        row["per_class"][j]["samples"] for row in rows)))
    return pairs


def totals(rows, data):
    result = {}
    for method in METHODS:
        runs = [r for r in rows if r["method"] == method]
        last = [read_json(ROOT / r["last_metrics"]) for r in runs]
        best = [read_json(ROOT / r["metrics"]) for r in runs]
        if not all(a["selection"] == b["selection"] and a["class_order"] == data.classes
                   for a, b in zip(last, best)):
            raise ValueError("Incompatible validation manifests or classes")
        summary = summarize(last)
        for scope, is_cv in (("fixed_val", False), ("cv", True)):
            subset = [row for row in last if (row["fold"] is not None) == is_cv]
            summary[scope]["location_pairs"] = pair_confusion(subset, data.labels)
            means = [r["top1"]["mean"] for r in summary[scope]["by_signer"].values()]
            summary[scope]["signer_mean_top1_spread"] = max(means) - min(means)
        result[method] = dict(last=summary, best=summarize(best), input_size=runs[0]["input_size"],
                              params=runs[0]["params"], training_seconds=sum(r["seconds"] for r in runs))
    return dict(representations=result, paired_deltas=paired_deltas(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = output_path(args.output_dir)
    plan = read_config(POSITION_CONFIG)
    frozen = read_frozen_backbone()
    torch.set_num_threads(frozen["training"]["num_threads"])
    if (plan["stage"] != "M3" or tuple(plan["representations"]) != METHODS or
            frozen["training_seeds"] != [0, 1, 2] or frozen["training"]["epochs"] != 50):
        raise ValueError("Unexpected P03 experiment design")
    data = ProtocolData(frozen)
    range_check = audit(data, plan, frozen["training"]["batch_size"])
    out.mkdir(parents=True, exist_ok=True)
    audit_path = out / "training_position_distribution.json"
    if audit_path.exists():
        if read_json(audit_path) != range_check:
            raise ValueError("The fixed-training grid prerequisite was changed")
    else:
        write_json(audit_path, range_check)
    if not range_check["passed"]:
        raise RuntimeError("STOP: training coordinates exceed the coverage limit")
    historical = {(r["seed"], r["fold"]): r for r in read_json(P02_DIR / "final_runs.json")}
    ledger = out / "run_ledger.jsonl"
    all_runs = []
    with ledger.open("x", encoding="utf-8") as journal:
        for method in METHODS:
            config = method_config(frozen, plan, method)
            size = representation_for(config["representation"]).size
            print(f"Starting {method} / {size} input dimensions", flush=True)
            for seed in frozen["training_seeds"]:
                seed_folds = []
                for fold in (None, 1, 2, 3, 4):
                    split = "fixed_val" if fold is None else f"fold_{fold}"
                    directory = out / method / f"seed_{seed}" / split
                    run = last_eval(run_one(config, directory, data, fold=fold, seed=seed), 50)
                    run.update(method=method, input_size=size)
                    if method == "e0":
                        compare_e0(run, historical[seed, fold])
                    all_runs.append(run)
                    journal.write(json.dumps(run) + "\n")
                    journal.flush()
                    print(f"{method} seed={seed} {split} epoch-50 Top-1={run['last_top1']:.2%}", flush=True)
                    if fold is not None:
                        seed_folds.append(run["last_top1"])
                if sum(seed_folds) / len(seed_folds) < 0.05:
                    raise RuntimeError(f"STOP: {method} seed {seed} four-fold last Top-1 below 5%")
    write_json(out / "runs.json", all_runs)
    write_json(out / "summary.json", totals(all_runs, data))
    with (out / "runtimes.csv").open("x", encoding="utf-8-sig", newline="") as f:
        fields = ["method", "seed", "fold", "input_size", "params", "seconds", "evaluation_seconds",
                  "last_evaluation_seconds", "output_dir"]
        csv_writer = csv.DictWriter(f, fields, extrasaction="ignore")
        csv_writer.writeheader()
        csv_writer.writerows(all_runs)
    write_json(out / "completion.json", dict(runs=len(all_runs), epochs=50, methods=list(METHODS),
                                             backbone_sha256=sha(ROOT / "configs/backbone_v1.yaml"),
                                             validation_scores_only=True, reproduced_p02_runs=15))


if __name__ == "__main__":
    main()

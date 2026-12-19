"""Check development-only runs and compare methods at matched seed and signer fold."""
from collections import Counter
import csv
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_development_supplement import PLAN, load_roster, read_json, run_key
from scripts.summarize_baseline import describe, summarize
from src.training.baseline import output_path, read_config
from src.training.final_protocol import load_freeze
from src.training.sanity import sha, write_json


def verify_run(key, row, cfg, expected, test_signers):
    folder = ROOT/row["output_dir"]
    if (row["config_sha256"] != expected["sha256"] or sha(folder/"config.yaml") != expected["sha256"]
            or sha(ROOT/row["checkpoint"]) != row["checkpoint_sha256"]
            or sha(ROOT/row["last_metrics"]) != row["last_metrics_sha256"]):
        raise ValueError(f"Inconsistent run artifacts: {key}")
    info = read_json(folder/"training.json")
    train, val = (info["data"][k] for k in ("train", "val"))
    people = set(train["signers"])
    held = set(val["signers"])
    condition = cfg["supplement"].get("condition")
    if (len(people) != (3 if condition == "three" else 6) or len(held) != 2
            or train["samples"] != (600 if condition else 1200) or val["samples"] != 400
            or people & held or test_signers & (people | held) or not info["environment"]["deterministic"]):
        raise ValueError(f"Incorrect signer selection: {key}")
    with (folder/"history.csv").open(encoding="utf-8-sig") as stream:
        history = list(csv.DictReader(stream))
    if ([int(r["epoch"]) for r in history] != list(range(1, 51))
            or not all(math.isfinite(float(v)) for r in history for v in r.values())
            or float(history[-1]["val_top1"]) != row["top1"]):
        raise ValueError(f"Invalid training history: {key}")


def paired(values):
    return dict(**describe(values), positive=sum(x > 1e-12 for x in values),
                tied=sum(abs(x) <= 1e-12 for x in values), deltas=values)


def comparisons(scores, pairs):
    return {a+"-"+b:paired([v-w for v, w in zip(scores[a], scores[b], strict=True)]) for a, b in pairs}


def analyze(plan, out):
    load_freeze()
    jobs = load_roster(out, plan)
    added = read_json(out/"index.json")
    previous = read_json(ROOT/plan["source"]/"v2_development_index.json")
    if set(jobs) != set(added) or set(added) & set(previous):
        raise ValueError("Incomplete roster or name collision")
    test = set(read_config(ROOT/"configs/protocol_v1.yaml")["roles"]["test"])
    for key, row in added.items():
        verify_run(key, row, read_config(ROOT/jobs[key]["config"]), jobs[key], test)
    scores, briefs, aligned = {}, {}, {}
    seeds, folds = plan["seeds"], plan["folds"]
    methods = plan["probe"]["methods"]
    for key, row in {**previous, **added}.items():
        path = ROOT/row["last_metrics"]
        if sha(path) != row["last_metrics_sha256"]:
            raise ValueError(f"Metrics changed: {key}")
        metric = read_json(path)
        if (metric["epoch"] != plan["epoch"] or metric["split"] != "val" or metric["vocabulary"] != "V2"
                or (metric["seed"], metric["fold"]) != (row["seed"], row["fold"])
                or metric["checkpoint_sha256"] != row["checkpoint_sha256"]):
            raise ValueError(f"Unexpected metric: {key}")
        predictions = read_json(path.parent/"predictions.json")
        truth = [(p["sample_id"], p["true_class"]) for p in predictions]
        if truth != aligned.setdefault(row["fold"], truth) or len(set(truth)) != 400:
            raise ValueError(f"Unmatched validation sequences: {key}")
        if sum(p["true_class"] == p["predicted_class"] for p in predictions)/400 != metric["top1"]:
            raise ValueError(f"Inconsistent validation accuracy: {key}")
        scores[key] = metric["top1"]
    for method in methods:
        rows = []
        for seed in seeds:
            for fold in [None, *folds]:
                key = run_key(method, seed, fold)
                src = added if key in added else previous
                rows.append(read_json(ROOT/src[key]["last_metrics"]))
        briefs[method] = summarize(rows)
    order = [(s, f) for s in seeds for f in folds]
    cv = {m:[scores[run_key(m, s, f)] for s, f in order] for m in methods}
    norm_pairs = [("center", "e0"), ("fixed_scale", "center"), ("e1", "fixed_scale"),
                  ("e1", "center"), ("e2", "e1"), ("e3", "e2"), ("e3", "e1")]
    conditions = {}
    for condition in plan["diversity"]["conditions"]:
        conditions[condition] = {}
        for m in plan["diversity"]["methods"]:
            halves = [[scores[run_key(f"{m}_{condition}_{h}", s, f)] for s, f in order]
                      for h in plan["diversity"]["halves"]]
            conditions[condition][m] = np.mean(halves, axis=0).tolist()
    conditions["full"] = {m:cv[m] for m in plan["diversity"]["methods"]}
    method_pairs = [("e7", "e6"), ("e8", "e7"), ("e8", "e6")]
    sizes = {}
    for condition, items in conditions.items():
        means = {m:describe(np.mean(np.array(vals).reshape(len(seeds), len(folds)), axis=1).tolist())
                 for m, vals in items.items()}
        sizes[condition] = dict(by_seed=means, paired=comparisons(items, method_pairs), by_run=items)
    change = {m:[a-b for a, b in zip(conditions["rotating"][m], conditions["three"][m])]
              for m in plan["diversity"]["methods"]}
    probe = read_json(out/"signer_probe.json")
    probe_rows = {(r["method"], r["seed"], r["fold"]):r for r in probe["results"]}
    if len(probe_rows) != len(order)*len(methods):
        raise ValueError("Incomplete probe matrix")
    pooled = {m:[probe_rows[m, s, f]["pooled"]["accuracy"] for s, f in order] for m in methods}
    location = {m:[probe_rows[m, s, f]["location"]["accuracy"] for s, f in order]
                for m in ("e5", "e6", "e7", "e8")}
    probe_pairs = norm_pairs+[("e4_g4", "e3"), ("e5", "e4_g4"), ("e6", "e5"), *method_pairs, ("e8", "e4_g4")]
    report = dict(validation=briefs, order=order, normalization=comparisons(cv, norm_pairs),
                  diversity=sizes, diversity_change={m:paired(v) for m, v in change.items()},
                  interactions=comparisons(change, method_pairs),
                  probe=probe["summary"], probe_by_fold={m:np.mean(np.reshape(v, (len(seeds), len(folds))), axis=0).tolist()
                                                        for m, v in pooled.items()},
                  probe_deltas=comparisons(pooled, probe_pairs),
                  location_deltas=comparisons(location, method_pairs),
                  quality_probe=describe([r["accuracy"] for r in probe["quality"].values()]),
                  workers=dict(Counter(r["pid"] for r in added.values())),
                  verified_runs=len(added), code_sha256=sha(__file__))
    write_json(out/"summary.json", report)
    print(f"Verified {len(added)} new runs, {len(previous)} references and {len(probe_rows)} probes")


if __name__ == "__main__":
    plan = read_config(PLAN)
    analyze(plan, output_path(plan["output"]))

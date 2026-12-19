"""Reproduce exploratory recording-quality controls and verify subset membership."""
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.probe_development_signers import linear_probe, targets
from scripts.run_development_supplement import PLAN, load_roster, read_json, run_key, subset
from scripts.summarize_baseline import describe
from src.training.baseline import ProtocolData, output_path, read_config, setup
from src.training.final_protocol import load_freeze
from src.training.sanity import write_json


def verify_subsets(plan, out, fold, train):
    design = plan["diversity"]
    for condition in design["conditions"]:
        combined = []
        for half in design["halves"]:
            selected = subset(train, condition, half, design["split_seed"], fold)
            ids = [s["sample_id"] for s in selected]
            combined.extend(ids)
            digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
            for method in design["methods"]:
                for seed in plan["seeds"]:
                    key = run_key(f"{method}_{condition}_{half}", seed, fold)
                    info = read_json(out/"runs"/key/"training.json")
                    if info["data"]["train"]["sequence_ids_sha256"] != digest:
                        raise ValueError(f"Training selection changed: {key}")
        if Counter(combined) != Counter(s["sample_id"] for s in train):
            raise ValueError("The two halves do not partition the source training data")


def main():
    load_freeze()
    plan = read_config(PLAN)
    out = output_path(plan["output"])
    load_roster(out, plan)
    probe = read_json(out/"signer_probe.json")
    source = read_json(ROOT/plan["source"]/"v2_development_index.json")
    cfg = read_config(ROOT/source["e0_s0_f1"]["config"])
    setup(cfg)
    data = ProtocolData(cfg)
    rows = []
    for fold in plan["folds"]:
        val, _ = data.samples(fold, "val")
        train, _ = data.samples(fold, "train")
        verify_subsets(plan, out, fold, train)
        people, labels, _, groups = targets(val, plan["probe"], fold)
        features = np.asarray([[len(s["time_mask"]), *(~s["hand_valid"]).mean(0)] for s in val])
        inputs = {"length":features[:, :1], "missing":features[:, 1:], "both":features}
        scores = {k:linear_probe(x, labels, groups, plan["probe"]["ridge"]) for k, x in inputs.items()}
        if scores["both"] != probe["quality"][str(fold)]:
            raise ValueError("Combined quality control failed to reproduce")
        means = {person:features[labels == i].mean(0).tolist() for person, i in zip(people, (-1, 1))}
        rows.append(dict(fold=fold, signers=people, scores=scores, means=means))
    summary = {k:describe([r["scores"][k]["accuracy"] for r in rows]) for k in ("length", "missing", "both")}
    result = dict(rows=rows, summary=summary, exploratory=True)
    path = out/"quality_controls.json"
    if not path.exists():
        write_json(path, result)
    if read_json(path) != result:
        raise ValueError("Recording-quality controls differ from the saved output")
    print("Quality checks and complementary training subsets verified")


if __name__ == "__main__":
    main()

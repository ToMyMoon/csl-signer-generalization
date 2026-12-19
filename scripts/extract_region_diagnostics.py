"""Replay V2 development models with intact and exchanged position encoders."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_development_supplement import DevelopmentView, data_for, read_json, run_key
from src.features.learnable_regions import PAIRED, UNPAIRED
from src.training.baseline import batches, build_model, output_path, read_config, setup
from src.training.final_protocol import load_freeze
from src.training.sanity import sha, write_json

CONFIG = ROOT / "configs/region_diagnostics_v2.yaml"
EXCHANGES = {"e6": ("e7", "e8"), "e7": ("e6",), "e8": ("e6",)}


def geometry(encoder):
    """Use outward-positive offsets, and log scale for differences between sides."""
    values = dict(zip(UNPAIRED, encoder.bounded(encoder.single_raw).tolist()))
    for region, pair in zip(PAIRED, encoder.bounded(encoder.paired_raw).tolist()):
        for side, params in zip(("left", "right"), pair):
            values[region + "_" + side] = params
    for name, raw in (("arm", encoder.arm_log_raw), ("other_hand", encoder.other_log_raw)):
        scale = float(encoder.log_limit * raw.tanh())
        values[name] = [0., 0., scale, scale]
    return values


def checked_model(entry, plan, key, ids):
    cfg = read_config(ROOT / entry["config"])
    setup(cfg)
    for field in ("checkpoint", "config", "last_metrics"):
        if sha(ROOT / entry[field]) != entry[field + "_sha256"]:
            raise ValueError(f"{key}: changed {field}")
    cp = torch.load(ROOT / entry["checkpoint"], map_location="cpu", weights_only=True)
    fold = entry["fold"]
    data = data_for(cfg)
    if "supplement" in cfg:
        data = DevelopmentView(data, cfg)
    if (cfg["dataset"]["vocabulary"] != "V2" or cp["epoch"] != plan["epoch"]
            or cp["config_sha256"] != entry["config_sha256"] or cp["fold"] != fold
            or run_key(entry["method"], cfg["training"]["seed"], fold) != key
            or data.hashes != cp["data"]["features"] or data.classes != cp["data"]["class_order"]):
        raise ValueError(f"{key}: invalid checkpoint provenance")
    for split in ("train", "val"):
        samples, info = data.samples(fold, split)
        if info != cp["data"][split] or ids[split] != [s["sample_id"] for s in samples]:
            raise ValueError(f"{key}: changed split or order")
    model, rep = build_model(cfg, data.classes)
    model.load_state_dict(cp["model_state"])
    return model.eval(), rep


def replay(model, rep, prepared, method, swaps, save_features):
    scores = {k: [] for k in [method, *swaps]}
    features = []
    for b in prepared:
        x = rep.transform(b)
        mask = b["time_mask"]
        if save_features:
            if method == "e1":
                features.append(x[mask])
            elif method in ("e2", "e3", "e4_g4"):
                features.append(x[mask][:, 168:])
            else:
                features.append(x[mask][:, -30:])
        for k, net in [(method, getattr(model, "backbone", model)), *swaps.items()]:
            scores[k].append(net(x, mask))
    logits = {k: torch.cat(v).numpy() for k, v in scores.items()}
    if not all(np.isfinite(a).all() for a in logits.values()):
        raise ValueError("Nonfinite scores")
    return logits, torch.cat(features).numpy() if save_features else None


@torch.inference_mode()
def extract(plan, source, fold, out):
    cfg = read_config(ROOT / source[run_key("e6", 0, fold)]["config"])
    setup(cfg)
    data = data_for(cfg)
    ids, people, prepared = {}, {}, {}
    arrays, params = {}, {}
    for split, size in (("train", 6), ("val", 2)):
        samples, info = data.samples(fold, split)
        ids[split] = [s["sample_id"] for s in samples]
        people[split] = info["signers"]
        cells = {(s["signer_id"], s["class_id"]) for s in samples}
        if (len(people[split]) != size or len(samples) != size*200
                or cells != {(p, c) for p in people[split] for c in data.classes}):
            raise ValueError("Incomplete word / signer matrix")
        prepared[split] = list(batches(samples, cfg["training"]["batch_size"]))
        arrays[split + "_lengths"] = np.array([len(s["time_mask"]) for s in samples])
        arrays[split + "_order"] = np.array(sorted(range(len(samples)), key=lambda i: (
            samples[i]["signer_id"], samples[i]["class_id"])))
    if (set(people["train"]) & set(people["val"])
            or set(data.protocol["roles"]["test"]) & set(people["train"] + people["val"])):
        raise ValueError("Overlapping participants")
    for seed in plan["seeds"]:
        models = {}
        for m in plan["methods"]:
            key = run_key(m, seed, fold)
            models[m] = checked_model(source[key], plan, key, ids)
        for m, (model, rep) in models.items():
            entry = source[run_key(m, seed, fold)]
            if m in ("e7", "e8"):
                params[f"{m}_{seed}"] = geometry(model.encoder)
            for split in ("train", "val"):
                if split == "train" and seed and m not in EXCHANGES:
                    continue
                swap = {k: models[k][0].backbone for k in EXCHANGES.get(m, ())}
                logits, features = replay(model, rep, prepared[split], m, swap,
                                          seed == 0 or m in ("e7", "e8"))
                if split == "val":
                    reference = read_json((ROOT / entry["last_metrics"]).parent / "predictions.json")
                    predicted = [data.classes[i] for i in logits[m].argmax(1)]
                    if list(zip(ids[split], predicted)) != [(r["sample_id"], r["predicted_class"])
                                                           for r in reference]:
                        raise ValueError("Failed to reproduce saved validation predictions")
                if features is not None:
                    if len(features) != arrays[split + "_lengths"].sum() or not np.isfinite(features).all():
                        raise ValueError("Invalid frame features")
                    arrays[f"{split}_x_{m}_{seed}"] = features
                for backbone, score in logits.items():
                    arrays[f"{split}_y_{backbone}_{m}_{seed}"] = score[arrays[split + "_order"]]
        print(f"fold {fold}, seed {seed}: {len(models)} validation predictions reproduced per sample", flush=True)
    write_json(out/f"fold{fold}.json", dict(people=people, params=params, ids=ids, classes=data.classes,
                                          gloss=[data.labels[c] for c in data.classes]))
    np.savez_compressed(out/f"fold{fold}.npz", **arrays)
    return people["val"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output")
    args = parser.parse_args()
    start = time.perf_counter()
    plan = read_config(args.config)
    load_freeze()
    source = read_json(ROOT/plan["source"])
    extra = read_json(ROOT/plan["supplement"])
    source.update({k: v for k, v in extra.items() if v["method"] == "e2"})
    out = output_path(args.output or plan["output"])
    out.mkdir(parents=True, exist_ok=False)
    validation = []
    for fold in plan["folds"]:
        validation.extend(extract(plan, source, fold, out))
    if len(set(validation)) != 8:
        raise ValueError("Expected eight distinct validation participants")
    write_json(out/"extraction.json", dict(plan=plan, script=sha(__file__), config=sha(args.config),
               sources={k: sha(ROOT/plan[k]) for k in ("source", "supplement")},
               seconds=time.perf_counter()-start))


if __name__ == "__main__":
    main()

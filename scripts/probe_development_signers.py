"""Measure linear recoverability of development IDs across disjoint word sets."""
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_development_supplement import (
    PLAN, DevelopmentView, data_for, load_roster, ordered, read_json, run_key,
)
from scripts.summarize_baseline import describe
from src.features.gruber_regions import REGIONS
from src.training.baseline import batches, build_model, forward, output_path, read_config, setup
from src.training.final_protocol import load_freeze
from src.training.sanity import sha, write_json


def word_groups(classes, settings):
    words = ordered(set(classes), settings["word_seed"])
    groups = {c:i % settings["word_folds"] for i, c in enumerate(words)}
    return np.asarray([groups[c] for c in classes])


def linear_probe(features, labels, groups, ridge):
    """Fit once per word split. Scaling and targets use probe-training words only."""
    x = np.asarray(features, dtype=np.float64)
    if not np.isfinite(x).all() or not len(x) == len(labels) == len(groups):
        raise ValueError("Invalid feature matrix or targets")
    predictions = np.empty_like(labels)
    fold_scores = []
    for group in sorted(set(groups)):
        held = groups == group
        fit = x[~held]
        if labels[~held].sum() != 0 or labels[held].sum() != 0:
            raise ValueError("Each word must have both signers")
        std = fit.std(axis=0)
        scaled = (x-fit.mean(axis=0))/np.where(std > 1e-8, std, 1.)
        train = scaled[~held]
        gram = train.T @ train + len(train)*ridge*np.eye(train.shape[1])
        weights = np.linalg.solve(gram, train.T @ labels[~held])
        predictions[held] = np.where(scaled[held] @ weights >= 0, 1, -1)
        fold_scores.append(float(np.mean(predictions[held] == labels[held])))
    cm = [[int(np.sum((labels == i) & (predictions == j))) for j in (-1, 1)] for i in (-1, 1)]
    return dict(accuracy=float(np.mean(predictions == labels)), per_word_fold=fold_scores,
                confusion=cm, by_signer=[row[i]/sum(row) for i, row in enumerate(cm)])


def targets(samples, settings, fold):
    people = sorted({s["signer_id"] for s in samples})
    words = [s["class_id"] for s in samples]
    cells = Counter((s["signer_id"], s["class_id"]) for s in samples)
    if len(people) != 2 or any(cells[p, w] != 1 for p in people for w in set(words)):
        raise ValueError("Require two validation signers for each word")
    labels = np.array([-1 if s["signer_id"] == people[0] else 1 for s in samples])
    rng = np.random.default_rng(settings["negative_control_seed"]+fold)
    signs = dict(zip(sorted(set(words)), rng.choice([-1, 1], size=len(set(words)))))
    permuted = labels*np.array([signs[w] for w in words])
    return people, labels, permuted, word_groups(words, settings)


@torch.inference_mode()
def extract(row, cfg, data, samples):
    checkpoint = ROOT/row["checkpoint"]
    if sha(checkpoint) != row["checkpoint_sha256"] or sha(ROOT/row["config"]) != row["config_sha256"]:
        raise ValueError("Checkpoint or configuration changed")
    cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (cp["epoch"] != 50 or cp["config_sha256"] != row["config_sha256"] or cp["fold"] != row["fold"]
            or cp["data"]["features"] != data.hashes or cp["data"]["class_order"] != data.classes
            or set(cp["data"]["train"]["signers"]) & {s["signer_id"] for s in samples}):
        raise ValueError("Probe requires a matching frozen model on disjoint recognition participants")
    model, rep = build_model(cfg, data.classes)
    model.load_state_dict(cp["model_state"])
    model.eval()
    backbone = getattr(model, "backbone", model)
    pooled, positions, predicted = [], [], []

    def capture(module, args):
        pooled.append(args[0].cpu().numpy())

    handle = backbone.classifier.register_forward_pre_hook(capture)
    try:
        for batch in batches(samples, cfg["training"]["batch_size"]):
            if hasattr(model, "encoder"):
                inputs = model.encoder(batch)
                mask = batch["time_mask"]
                logits = model.backbone(inputs, mask)
                location = inputs[..., -2*len(REGIONS):]
                positions.append(((location*mask[..., None]).sum(1)/mask.sum(1, keepdim=True)).numpy())
            else:
                logits = forward(model, rep, batch)
            predicted.extend(data.classes[i] for i in logits.argmax(1).tolist())
    finally:
        handle.remove()
    reference = read_json((ROOT/row["last_metrics"]).parent/"predictions.json")
    if [(s["sample_id"], c) for s, c in zip(samples, predicted)] != [
            (r["sample_id"], r["predicted_class"]) for r in reference]:
        raise ValueError("Probe pass failed to reproduce the saved validation predictions")
    return np.concatenate(pooled), np.concatenate(positions) if positions else None


def run(plan, out):
    start = time.perf_counter()
    load_freeze()
    load_roster(out, plan)
    source = read_json(ROOT/plan["source"]/"v2_development_index.json")
    supplement = read_json(out/"index.json")
    settings = plan["probe"]
    results, controls, partitions = [], {}, {}
    for fold in plan["folds"]:
        base = read_config(ROOT/source[run_key("e0", 0, fold)]["config"])
        setup(base)
        samples, _ = data_for(base).samples(fold, "val")
        people, labels, shuffled, groups = targets(samples, settings, fold)
        partitions[fold] = dict(signers=people, words={s["class_id"]:int(g) for s, g in zip(samples, groups)})
        quality = [[len(s["time_mask"]), *(~s["hand_valid"]).mean(0)] for s in samples]
        controls[fold] = linear_probe(quality, labels, groups, settings["ridge"])
        for method in settings["methods"]:
            for seed in plan["seeds"]:
                key = run_key(method, seed, fold)
                row = supplement[key] if key in supplement else source[key]
                config = read_config(ROOT/row["config"])
                setup(config)
                data = data_for(config)
                if "supplement" in config:
                    data = DevelopmentView(data, config)
                val, info = data.samples(fold, "val")
                if info["signers"] != people or [s["sample_id"] for s in val] != [s["sample_id"] for s in samples]:
                    raise ValueError("Inconsistent validation sample order")
                pooled, location = extract(row, config, data, val)
                if pooled.shape != (len(labels), 64):
                    raise ValueError("Only probe the shared 64-dimensional representation")
                result = dict(method=method, fold=fold, seed=seed, signers=people,
                              pooled=linear_probe(pooled, labels, groups, settings["ridge"]),
                              shuffled=linear_probe(pooled, shuffled, groups, settings["ridge"]))
                if location is not None:
                    result["location"] = linear_probe(location, labels, groups, settings["ridge"])
                results.append(result)
        print(f"Fold {fold}: {people}, {len(results)} cumulative models checked", flush=True)
    summary = {}
    for method in settings["methods"]:
        rows = [r for r in results if r["method"] == method]
        summary[method] = {k:describe([r[k]["accuracy"] for r in rows])
                           for k in ("pooled", "shuffled", "location") if k in rows[0]}
    write_json(out/"signer_probe.json", dict(settings=settings, partitions=partitions, quality=controls,
                                            results=results, summary=summary, seconds=time.perf_counter()-start,
                                            source_sha256=sha(__file__)))


if __name__ == "__main__":
    plan = read_config(PLAN)
    run(plan, output_path(plan["output"]))

"""Development-only V2 controls using the frozen M6 GRU implementation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
from itertools import product
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_final_evaluation import dump_yaml, read_json, run_key
from src.features.representations import hand_shape, WRIST, MIDDLE_MCP
from src.training.baseline import ProtocolData, batches, evaluate, fit, output_path, read_config, setup
from src.training.final_protocol import load_freeze, relative
from src.training.sanity import sha, write_json


PLAN = ROOT/"configs/supplement_v2.yaml"
DATA = {}


def ordered(values, key):
    return sorted(values, key=lambda value:hashlib.sha256(f"{key}:{value}".encode()).digest())


def subset(samples, condition, half, split_seed, fold):
    """Complementary halves balance each signer's contribution across both arms."""
    signers = ordered({s["signer_id"] for s in samples}, f"{split_seed}:people:{fold}")
    words = ordered({s["class_id"] for s in samples}, f"{split_seed}:words:{fold}")
    if len(signers) != 6 or len(words) % 2 or condition not in ("three", "rotating") or half not in (0, 1):
        raise ValueError("Expected six signers, two complementary halves and an even vocabulary")
    sides = {person:i//3 for i, person in enumerate(signers)}
    assignment = {word:half ^ (i % 2 if condition == "rotating" else 0) for i, word in enumerate(words)}
    selected = [s for s in samples if sides[s["signer_id"]] == assignment[s["class_id"]]]
    expected = {(person, word) for person in signers for word in words if sides[person] == assignment[word]}
    if len(selected) != len(expected) or {(s["signer_id"], s["class_id"]) for s in selected} != expected:
        raise ValueError("Missing or duplicated person/word cell")
    return selected


def palm_reference(samples, epsilon):
    """Verify mask equivalence and compute the scalar on the supplied split only."""
    lengths = []
    for batch in batches(samples, 32):
        _, valid = hand_shape(batch, epsilon)
        if not torch.equal(valid, batch["hand_mask"]):
            raise ValueError("E0/E1 masks differ. A matched raw-coordinate control is required.")
        xyz = batch["hand_xyz"]
        distances = torch.linalg.vector_norm(xyz[..., MIDDLE_MCP, :2]-xyz[..., WRIST, :2], dim=-1)
        lengths.append(distances[valid[..., WRIST]].numpy())
    scale = float(np.median(np.concatenate(lengths)))
    if not np.isfinite(scale) or scale < epsilon:
        raise ValueError("Degenerate palm reference")
    return scale


def centered(sample, scale):
    xyz = sample["hand_xyz"]
    delta = (xyz-xyz[..., WRIST:WRIST+1, :])/np.float32(scale)
    return dict(sample, hand_xyz=np.where(sample["hand_mask"][..., None], delta, np.float32(0)))


class DevelopmentView:
    """Present selected or transformed samples without changing the source cache."""
    def __init__(self, data, config):
        self.protocol, self.classes = data.protocol, data.classes
        self.labels, self.version, self.hashes = data.labels, data.version, data.hashes
        self.fold = config["fold"]
        self.splits = {}
        settings = config["supplement"]
        for role in ("train", "val"):
            samples, info = data.samples(self.fold, role)
            if role == "train" and "condition" in settings:
                samples = subset(samples, settings["condition"], settings["half"],
                                 settings["split_seed"], self.fold)
            if "center_scale" in settings:
                samples = [centered(s, settings["center_scale"]) for s in samples]
            ids = [s["sample_id"] for s in samples]
            people = sorted({s["signer_id"] for s in samples})
            info = dict(info, signers=people, samples=len(samples),
                        sequence_ids_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest())
            self.splits[role] = samples, info
        train, val = (set(self.splits[r][1]["signers"]) for r in ("train", "val"))
        if train & val or (train | val) & set(self.protocol["roles"]["test"]):
            raise ValueError("Non-disjoint signer sets")

    def samples(self, fold, role):
        if fold != self.fold or role not in self.splits:
            raise ValueError("Only the configured development splits are available")
        return self.splits[role]


def data_for(config):
    key = config["representation"].get("face_bundle")
    if key not in DATA:
        DATA[key] = ProtocolData(config)
    return DATA[key]


def prepare(plan, out):
    frozen = load_freeze()
    if plan["vocabulary"] != "V2" or plan["epoch"] != frozen["epoch"] or plan["seeds"] != frozen["seeds"]:
        raise ValueError("Unexpected development settings")
    if plan["source"] != frozen["output_dir"]:
        raise ValueError("Reference directory disagrees with freeze")
    original = read_json(ROOT/plan["source"]/"v2_development_index.json")
    norm, diversity = plan["normalization"], plan["diversity"]
    position = read_config(ROOT/"configs/position_representations_v1.yaml")
    e2 = dict(position["representations"]["e2"], palm_epsilon=position["palm_epsilon"])
    folds = list(plan["folds"])
    if norm["include_fixed_validation"]:
        folds.append(None)
    setup(read_config(ROOT/original["e0_s0_fixed"]["config"]))
    data = ProtocolData(read_config(ROOT/original["e0_s0_fixed"]["config"]))
    references = {}
    for fold in folds:
        train, _ = data.samples(fold, "train")
        references[fold] = palm_reference(train, norm["epsilon"])
    palm_reference(data.samples(None, "val")[0], norm["epsilon"])
    jobs = {}
    for method, seed, fold in product(norm["methods"], plan["seeds"], folds):
        source = original[run_key("e0", seed, fold)]
        config = read_config(ROOT/source["config"])
        config["supplement"] = dict(method=method)
        if method == "e2":
            config["representation"] = e2
        elif method in ("center", "fixed_scale"):
            config["supplement"]["center_scale"] = references[fold] if method == "fixed_scale" else 1.0
        else:
            raise ValueError(method)
        jobs[run_key(method, seed, fold)] = config
    for method, condition, half, seed, fold in product(
            diversity["methods"], diversity["conditions"], diversity["halves"], plan["seeds"], plan["folds"]):
        source = original[run_key(method, seed, fold)]
        config = read_config(ROOT/source["config"])
        config["supplement"] = dict(method=method, condition=condition, half=half,
                                    split_seed=diversity["split_seed"])
        jobs[run_key(f"{method}_{condition}_{half}", seed, fold)] = config
    out.mkdir(parents=True, exist_ok=False)
    roster = {}
    for key, config in jobs.items():
        config["output_dir"] = relative(out/"runs"/key)
        config["supplement"]["study"] = plan["study"]
        config["supplement"]["runner_sha256"] = sha(__file__)
        config["supplement"]["development_only"] = True
        path = out/"configs"/f"{key}.yaml"
        dump_yaml(path, config)
        roster[key] = dict(config=relative(path), sha256=sha(path))
    write_json(out/"roster.json", dict(jobs=roster, plan=plan, runner_sha256=sha(__file__),
                                      protocol_sha256=sha(ROOT/"docs/supplement_protocol.md"),
                                      reference_index_sha256=sha(ROOT/plan["source"]/"v2_development_index.json")))
    print(f"Registered {len(jobs)} jobs, mask equivalence confirmed. Training medians: {references}", flush=True)


def load_roster(out, plan):
    roster = read_json(out/"roster.json")
    if (plan != roster["plan"] or sha(__file__) != roster["runner_sha256"]
            or sha(ROOT/"docs/supplement_protocol.md") != roster["protocol_sha256"]
            or sha(ROOT/plan["source"]/"v2_development_index.json") != roster["reference_index_sha256"]):
        raise ValueError("Supplement study definition changed")
    for entry in roster["jobs"].values():
        if sha(ROOT/entry["config"]) != entry["sha256"]:
            raise ValueError("Registered configuration changed")
    return roster["jobs"]


def execute(path, train=True, smoke=False):
    started = time.perf_counter()
    config = read_config(path)
    if config["supplement"]["runner_sha256"] != sha(__file__) or config["augmentation"]["enabled"]:
        raise ValueError("Run with the registered development adapter and no augmentation")
    view = DevelopmentView(data_for(config), config)
    folder = output_path(config["output_dir"])
    if smoke:
        for role in ("train", "val"):
            samples, info = view.splits[role]
            small = [s for s in samples if s["target"] < 4]
            view.splits[role] = small, dict(info, samples=len(small), smoke=True)
    if train:
        result = fit(path, config, view)
        if result["initial_train_loss"] <= result["final_train_loss"]:
            raise RuntimeError(f"Loss failed to decrease for {path}")
    checkpoint = folder/"last.pt"
    destination = folder/"evaluation_last" if train else folder/"independent_val"
    metric = evaluate(path, checkpoint, "val", output_dir=destination, config=config, data=view)
    if metric["epoch"] != config["training"]["epochs"]:
        raise ValueError("Unexpected checkpoint epoch")
    row = dict(method=config["supplement"]["method"], seed=metric["seed"], fold=metric["fold"],
               config=relative(path), config_sha256=sha(path), output_dir=relative(folder),
               last_metrics=relative(destination/"metrics.json"), last_metrics_sha256=sha(destination/"metrics.json"),
               checkpoint=relative(checkpoint), checkpoint_sha256=sha(checkpoint), pid=os.getpid(),
               seconds=time.perf_counter()-started, top1=metric["top1"])
    if train:
        write_json(folder/"completed.json", row)
    return row


def run(out, plan, jobs):
    if not (out/"smoke.json").exists():
        raise ValueError("Run the development sanity check first")
    start = time.perf_counter()
    rows = {}
    with ProcessPoolExecutor(max_workers=plan["workers"]) as pool:
        pending = {}
        for key, entry in jobs.items():
            receipt = out/"runs"/key/"completed.json"
            if receipt.exists():
                row = read_json(receipt)
                if (row["config_sha256"] != entry["sha256"] or sha(ROOT/row["checkpoint"]) != row["checkpoint_sha256"]
                        or sha(ROOT/row["last_metrics"]) != row["last_metrics_sha256"]):
                    raise ValueError(f"Changed run {key}")
                rows[key] = row
            else:
                pending[pool.submit(execute, ROOT/entry["config"])] = key
        try:
            for future in as_completed(pending):
                key = pending[future]
                rows[key] = future.result()
                print(f"{len(rows)}/{len(jobs)} {key} {rows[key]['seconds']:.1f}s", flush=True)
        except BaseException:
            for future in pending:
                future.cancel()
            raise
    write_json(out/"index.json", {key:rows[key] for key in jobs})
    write_json(out/"timing.json", dict(session_seconds=time.perf_counter()-start,
                                      job_seconds=sum(r["seconds"] for r in rows.values())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "smoke", "train", "evaluate"))
    parser.add_argument("--config", type=Path, default=PLAN)
    parser.add_argument("--job")
    args = parser.parse_args()
    plan = read_config(args.config)
    out = output_path(plan["output"])
    if args.phase == "prepare":
        return prepare(plan, out)
    load_freeze()
    jobs = load_roster(out, plan)
    if args.phase == "smoke":
        results = []
        for key in ("center_s0_f1", "fixed_scale_s0_f1", "e2_s0_f1",
                    "e6_three_0_s0_f1", "e8_rotating_1_s0_f1"):
            config = deepcopy(read_config(ROOT/jobs[key]["config"]))
            config["output_dir"] = relative(out/"smoke"/key)
            config["training"]["epochs"] = 4
            path = out/"smoke"/f"{key}.yaml"
            dump_yaml(path, config)
            results.append(execute(path, smoke=True))
        write_json(out/"smoke.json", results)
        print("Five tiny-subset fits, gradient checks, checkpoint reloads and evaluations passed")
    elif args.phase == "evaluate":
        print(execute(ROOT/jobs[args.job]["config"], train=False))
    else:
        run(out, plan, jobs)


if __name__ == "__main__":
    main()

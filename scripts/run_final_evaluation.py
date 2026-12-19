"""Freeze M6, run V2 development, and evaluate the locked holdout roster."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime
from itertools import product
from pathlib import Path
import subprocess
import sys
import time

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_position_range import POSITION_CONFIG, read_frozen_backbone
from scripts.audit_region_coverage import experiment_config
from scripts.run_learnable_region_experiments import make_config
from scripts.run_position_experiments import method_config, read_json
from src.training.baseline import CODE, ProtocolData, evaluate, fit, output_path, read_config
from src.training.final_protocol import FINAL_PROTOCOL, load_freeze, relative
from src.training.legacy_provenance import matches_pre_region_source
from src.training.sanity import sha, write_json


METHODS = ("e0", "e1", "e3", "e4_g4", "e5", "e6", "e7", "e8")
SEEDS = (0, 1, 2)
FOLDS = (None, 1, 2, 3, 4)
CONTRASTS = (
    ("e1", "e0"), ("e3", "e1"), ("e4_g4", "e3"), ("e5", "e4_g4"),
    ("e6", "e5"), ("e7", "e6"), ("e8", "e7"), ("e8", "e4_g4"),
)
SOURCES = {
    "e0":"m3_representations_20261203", "e1":"m3_representations_20261203",
    "e3":"m3_representations_20261203", "e4_g4":"m3_representations_20261203",
    "e5":"m4_regions_20261203", "e6":"m4_regions_20261203",
    "e7":"m5_learnable_20261203", "e8":"m5_learnable_20261203",
}
DEFINITIONS = [
    "configs/backbone_v1.yaml", "configs/position_representations_v1.yaml",
    "configs/gruber_regions_v1.yaml", "configs/learnable_regions_v1.yaml",
]
BOOTSTRAP_SEED = 20261203
BOOTSTRAP_DRAWS = 10000
MISSING_EDGES = (.1, .3)
ROADMAP_DECISIONS = "23629d2bf67ceec730143ace35198c0807082b45f0ef01ed1ccde517a73162f2"
PILOT = "e8_s0_f1"
LIMIT_SECONDS = 6 * 3600
_DATA = {}


def run_key(method, seed, fold):
    return f"{method}_s{seed}_f{fold}" if fold is not None else f"{method}_s{seed}_fixed"


def representations():
    plan = read_config(POSITION_CONFIG)
    backbone = read_frozen_backbone()
    configs = {m:method_config(backbone, plan, m) for m in METHODS[:4]}
    configs.update({m:experiment_config(name) for m, name in
                    (("e5", "e5_gruber_hard"), ("e6", "e6_gruber_smooth"))})
    configs.update({m:make_config(m) for m in ("e7", "e8")})
    return configs


def run_config(base, vocab, seed, fold, directory):
    config = deepcopy(base)
    config.update(stage="M6", fold=fold, output_dir=relative(directory))
    config["dataset"]["vocabulary"] = vocab
    config["training"]["seed"] = seed
    return config


def dump_yaml(path, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        yaml.safe_dump(config, stream, sort_keys=False, allow_unicode=True)


def path_hashes(files):
    return {relative(ROOT / p):sha(ROOT / p) for p in sorted(set(files), key=str)}


def dataset_files(configs):
    protocol_path = configs["e0"]["dataset"]["protocol"]
    protocol = read_config(ROOT/protocol_path)
    paths = [protocol_path, protocol["frame_manifest"]]
    for spec in protocol["vocabularies"].values():
        paths.extend([spec["path"], spec["cv_groups"], *spec["splits"].values()])
    for directory in (protocol["feature_dir"], configs["e5"]["representation"]["face_bundle"]):
        paths.extend(p for p in (ROOT/directory).iterdir() if p.suffix in (".npz", ".json"))
    return path_hashes(paths)


def prior_v1(configs, *, check_checkpoints):
    result = {}
    indexes = {src:read_json(ROOT/"outputs"/src/"runs.json") for src in set(SOURCES.values())}
    for method, seed, fold in product(METHODS, SEEDS, FOLDS):
        found, = [r for r in indexes[SOURCES[method]]
                  if (r["method"], r["seed"], r["fold"]) == (method, seed, fold)]
        directory = ROOT/found["output_dir"]
        original = directory/"config.yaml"
        checkpoint = directory/"last.pt"
        metric_path = ROOT/found["last_metrics"]
        metric = read_json(metric_path)
        expected = run_config(configs[method], "V1", seed, fold, directory)
        expected["stage"] = configs[method]["stage"]
        if read_config(original) != expected:
            raise ValueError(f"Existing training settings differ from the registered definition: {original}")
        check_metric(metric, "V1", seed, fold)
        checkpoint_hash = sha(checkpoint)
        if metric["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError(f"Historical checkpoint differs from its validation record: {checkpoint}")
        if check_checkpoints:
            cp = torch.load(checkpoint, weights_only=True, map_location="cpu")
            if (cp["epoch"] != 50 or cp["config_sha256"] != sha(original)
                    or not all(matches_pre_region_source(k, v, expected["stage"])
                               for k, v in cp["code_sha256"].items())):
                raise ValueError(f"Cannot verify checkpoint provenance: {checkpoint}")
        result[run_key(method, seed, fold)] = dict(
            method=method, seed=seed, fold=fold, output_dir=relative(directory),
            last_metrics=relative(metric_path), last_metrics_sha256=sha(metric_path),
            checkpoint=relative(checkpoint), checkpoint_sha256=checkpoint_hash,
            training_config=relative(original), training_config_sha256=sha(original),
        )
    return result


def check_metric(metric, vocab, seed, fold, split="val"):
    if (metric["vocabulary"], metric["epoch"], metric["seed"], metric["fold"], metric["split"]) != (
            vocab, 50, seed, fold, split):
        raise ValueError("Metric metadata differs from the registered run")
    signers = set(metric["selection"]["signers"])
    if len(signers) != 2 or bool(signers & {"Participant_06", "Participant_07"}) != (split == "test"):
        raise ValueError("Unexpected evaluation signer assignment")


def freeze(out):
    if FINAL_PROTOCOL.exists() or out.exists():
        raise FileExistsError("The freeze and its output directory must both be new")
    configs = representations()
    v1 = prior_v1(configs, check_checkpoints=True)
    code = path_hashes([*CODE, __file__, "scripts/evaluate.py",
                        "scripts/analyze_final_evaluation.py", "scripts/final_development_analysis.py",
                        "scripts/summarize_baseline.py", "scripts/audit_position_range.py",
                        "scripts/audit_region_coverage.py", "scripts/run_position_experiments.py",
                        "scripts/run_learnable_region_experiments.py", "scripts/plot_learnable_regions.py",
                        "src/training/final_protocol.py", "src/features/gruber_regions.py",
                        "src/features/learnable_regions.py", "src/datasets/region_face_anchors.py"])
    dataset = dataset_files(configs)
    dataset.update(path_hashes(["outputs/m4_regions_20261203/training_region_coverage.json"]))
    definitions = path_hashes(DEFINITIONS)
    runs, holdout = {}, {}
    for method, seed, fold in product(METHODS, SEEDS, FOLDS):
        key = run_key(method, seed, fold)
        directory = out/"v2"/method/f"seed_{seed}"/("fixed_val" if fold is None else f"fold_{fold}")
        config_path = out/"configs/v2"/f"{key}.yaml"
        dump_yaml(config_path, run_config(configs[method], "V2", seed, fold, directory))
        runs[key] = dict(method=method, seed=seed, fold=fold, output_dir=relative(directory),
                         config=relative(config_path), config_sha256=sha(config_path))
        if fold is not None:
            continue
        wrapper = out/"configs/v1_holdout"/f"{key}.yaml"
        old = v1[key]
        dump_yaml(wrapper, dict(read_config(ROOT/old["training_config"]), stage="M6"))
        holdout[f"V1_{key}"] = dict(
            **{k:old[k] for k in ("method", "seed", "checkpoint", "checkpoint_sha256",
                                  "training_config", "training_config_sha256")},
            config=relative(wrapper), config_sha256=sha(wrapper),
            output=relative(out/"holdout"/"V1"/key), vocabulary="V1",
        )
        holdout[f"V2_{key}"] = dict(
            method=method, seed=seed, checkpoint=relative(directory/"last.pt"),
            config=relative(config_path), config_sha256=sha(config_path),
            output=relative(out/"holdout"/"V2"/key), vocabulary="V2",
        )
    v1_index = out/"v1_development_index.json"
    write_json(v1_index, v1)
    marker = "### M6 冻结记录"
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    document = dict(
        stage="M6", frozen_at=now, epoch=50, main_metric="test Top-1",
        methods={m:runs[run_key(m, 0, None)]["config"] for m in METHODS},
        seeds=list(SEEDS), contrasts=[list(pair) for pair in CONTRASTS],
        bootstrap=dict(draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, unit="sequence_across_paired_seeds"),
        missing_both_hands_edges=list(MISSING_EDGES), output_dir=relative(out),
        definition_sha256=definitions, code_sha256=code, dataset_sha256=dataset,
        v1_development_index={relative(v1_index):sha(v1_index)}, runs=runs, holdout=holdout,
        log_marker=marker, roadmap_decisions_sha256=ROADMAP_DECISIONS,
    )
    dump_yaml(FINAL_PROTOCOL, document)
    with (ROOT/"docs/experiment_log.md").open("a", encoding="utf-8") as stream:
        stream.write(f"\n\n{marker}\n\n{now}，冻结 E0、E1、E3、E4（4×4）、E5、E6、E7、E8，"
                     "种子 0、1、2，主指标为固定划分第 50 轮的 test Top-1。V1 复用已有 checkpoint，"
                     "V2 复跑固定验证和四折。配置、源码、划分、特征和留出名册已登记。"
                     f"冻结时尚未运行留出评估。\n\n"
                     f"`configs/final_protocol_m6.yaml` SHA-256 `{sha(FINAL_PROTOCOL)}`。\n")
    load_freeze()
    print(f"Frozen {relative(FINAL_PROTOCOL)} {sha(FINAL_PROTOCOL)}", flush=True)


def fit_job(entry):
    started = time.perf_counter()
    config_path = ROOT/entry["config"]
    config = read_config(config_path)
    face = config["representation"].get("face_bundle")
    if face not in _DATA:
        _DATA[face] = ProtocolData(config)
    data = _DATA[face]
    directory = ROOT/entry["output_dir"]
    directory.parent.mkdir(parents=True, exist_ok=True)
    result = fit(config_path, config, data)
    checkpoint = directory/"last.pt"
    val_dir = directory/"evaluation_last"
    metric = evaluate(config_path, checkpoint, "val", output_dir=val_dir, config=config, data=data)
    check_metric(metric, "V2", entry["seed"], entry["fold"])
    if result["final_train_top1"] <= result["initial_train_top1"]:
        raise ValueError(f"Training accuracy failed to rise: {directory}")
    row = dict(**entry, last_metrics=relative(val_dir/"metrics.json"),
               last_metrics_sha256=sha(val_dir/"metrics.json"), checkpoint=relative(checkpoint),
               checkpoint_sha256=sha(checkpoint), wall_seconds=time.perf_counter()-started,
               fit_seconds=result["seconds"], last_top1=metric["top1"])
    write_json(directory/"m6_completed.json", row)
    return row


def fit_status(entry):
    location = ROOT/entry["output_dir"]/"m6_completed.json"
    row = read_json(location)
    if (any(row[key] != value for key, value in entry.items())
            or sha(ROOT/row["last_metrics"]) != row["last_metrics_sha256"]
            or sha(ROOT/row["checkpoint"]) != row["checkpoint_sha256"]):
        raise ValueError(f"Development result changed: {location}")
    check_metric(read_json(ROOT/row["last_metrics"]), "V2", entry["seed"], entry["fold"])
    return row


def train(frozen, out, workers):
    started = time.perf_counter()
    runs = frozen["runs"]
    pilot_path = out/"pilot.json"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if not pilot_path.exists():
            pilot_entry = runs[PILOT]
            existing = ROOT/pilot_entry["output_dir"]/"m6_completed.json"
            pilot = fit_status(pilot_entry) if existing.exists() else pool.submit(fit_job, pilot_entry).result()
            estimate = pilot["wall_seconds"] * len(runs)
            write_json(pilot_path, dict(pilot=pilot, conservative_serial_seconds=estimate,
                                        limit_seconds=LIMIT_SECONDS, accepted=estimate <= LIMIT_SECONDS))
            print(f"Pilot {pilot['wall_seconds']:.1f}s; conservative serial estimate {estimate/3600:.2f}h", flush=True)
        if not read_json(pilot_path)["accepted"]:
            raise RuntimeError("STOP: V2 timing projection exceeds 6 hours")
        done, pending = {}, {}
        for key, entry in runs.items():
            if (ROOT/entry["output_dir"]/"m6_completed.json").exists():
                done[key] = fit_status(entry)
            else:
                pending[pool.submit(fit_job, entry)] = key
        for future in as_completed(pending):
            key = pending[future]
            done[key] = future.result()
            row = done[key]
            print(f"{len(done):3}/{len(runs)} {key}: val {row['last_top1']:.2%}, {row['wall_seconds']:.1f}s", flush=True)
    write_json(out/"v2_development_index.json", done)
    write_json(out/"development_timing.json", dict(processes=workers, session_seconds=time.perf_counter()-started,
                                                  total_job_seconds=sum(r["wall_seconds"] for r in done.values())))


def holdout(frozen, out):
    from scripts.final_development_analysis import read_development

    started = time.perf_counter()
    developed = read_development(frozen, out)
    if not (out/"development_analysis.json").exists():
        raise ValueError("Complete V2 coverage and drift before opening the holdout")
    ready = {}
    for key, entry in frozen["holdout"].items():
        actual = sha(ROOT/entry["checkpoint"])
        expected = (entry["checkpoint_sha256"] if entry["vocabulary"] == "V1"
                    else developed["V2"][key.removeprefix("V2_")]["checkpoint_sha256"])
        if actual != expected:
            raise ValueError(f"Checkpoint changed: {key}")
        ready[key] = actual
    write_json(out/"holdout_ready.json", dict(freeze_sha256=sha(FINAL_PROTOCOL), checkpoint_sha256=ready))
    log_dir = out/"holdout_logs"
    log_dir.mkdir()
    for i, (key, entry) in enumerate(frozen["holdout"].items(), 1):
        with (log_dir/f"{key}.log").open("x", encoding="utf-8") as log:
            subprocess.run(
                [sys.executable, str(ROOT/"scripts/evaluate.py"), "--config", str(ROOT/entry["config"]),
                 "--checkpoint", str(ROOT/entry["checkpoint"]), "--split", "test", "--final-test",
                 "--output-dir", str(ROOT/entry["output"])],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        check_metric(read_json(ROOT/entry["output"]/"metrics.json"), entry["vocabulary"], entry["seed"], None, "test")
        print(f"Holdout {i}/{len(ready)} {key} recorded", flush=True)
    write_json(out/"holdout_timing.json", dict(seconds=time.perf_counter()-started, evaluations=len(ready)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "freeze", "train", "holdout"))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    out = output_path(args.output_dir)
    if args.phase == "preflight":
        prior = prior_v1(representations(), check_checkpoints=True)
        print(f"Verified {len(prior)} historical epoch-50 checkpoints", flush=True)
    elif args.phase == "freeze":
        freeze(out)
    else:
        frozen = load_freeze()
        if relative(out) != frozen["output_dir"]:
            raise ValueError("Use the frozen output directory")
        if args.phase == "train":
            train(frozen, out, args.workers)
        else:
            holdout(frozen, out)


if __name__ == "__main__":
    main()

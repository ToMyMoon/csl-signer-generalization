"""Train and independently evaluate each fold of the frozen signer partition."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.baseline import ProtocolData, fit, output_path, read_config
from src.training.sanity import write_json


def run_one(config, directory, data, *, fold=None, seed=0):
    directory = output_path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    run = deepcopy(config)
    run["fold"], run["training"]["seed"] = fold, seed
    run["output_dir"] = directory.relative_to(ROOT).as_posix()
    run_path = directory.with_suffix(".yaml")
    with run_path.open("x", encoding="utf-8") as f:
        yaml.safe_dump(run, f, sort_keys=False, allow_unicode=True)
    summary = fit(run_path, run, data)
    checkpoint = "leakage_final.pt" if run["training"]["shuffle_training_labels"] else "best.pt"
    with (directory / "independent_eval.log").open("x", encoding="utf-8") as log:
        subprocess.run(
            [sys.executable, str(ROOT / "scripts/evaluate.py"), "--config", str(run_path),
             "--checkpoint", str(directory / checkpoint), "--split", "val"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    metric_path = directory / "evaluation_val/metrics.json"
    metric = json.loads(metric_path.read_text(encoding="utf-8"))
    result = dict(seed=seed, fold=fold, params=summary["params"], best_epoch=summary["best_epoch"],
                  evaluated_epoch=metric["epoch"], top1=metric["top1"], top5=metric["top5"],
                  macro_per_class_top1=metric["macro_per_class_top1"],
                  initial_train_top1=summary["initial_train_top1"], final_train_top1=summary["final_train_top1"],
                  initial_train_loss=summary["initial_train_loss"], final_train_loss=summary["final_train_loss"],
                  seconds=summary["seconds"], evaluation_seconds=metric["seconds"],
                  metrics=metric_path.relative_to(ROOT).as_posix(), output_dir=run["output_dir"])
    print(f"{directory.name}: val Top-1 {result['top1']:.2%}, "
          f"train {result['final_train_top1']:.2%}, {result['seconds']:.1f}s", flush=True)
    return result


def run_cv(config, directory, data, seed):
    directory = output_path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    rows = [run_one(config, directory / f"fold_{fold['fold']}", data, fold=fold["fold"], seed=seed)
            for fold in data.protocol["cv_folds"]]
    report = dict(seed=seed, folds=rows, averages={
        field: sum(r[field] for r in rows) / len(rows)
        for field in ("top1", "top5", "macro_per_class_top1")
    })
    write_json(directory / "cross_validation.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = read_config(ROOT / args.config)
    config.pop("search", None)
    report = run_cv(config, args.output_dir, ProtocolData(config), args.seed)
    print(json.dumps(report["averages"]))


if __name__ == "__main__":
    main()

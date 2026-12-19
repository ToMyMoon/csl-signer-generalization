"""Run the V1 leakage control, limited four-fold search, freeze and E0 evaluation."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.cross_validate import run_cv, run_one
from scripts.summarize_baseline import summarize
from src.training.baseline import ProtocolData, output_path, read_config
from src.training.sanity import sha, write_json


def leakage_control(result, repetitions, seed, alpha):
    """One-sided permutation null, preserving each val signer's true label counts."""
    path = ROOT / result["metrics"]
    predictions = json.loads((path.parent / "predictions.json").read_text(encoding="utf-8"))
    classes = sorted({r["true_class"] for r in predictions})
    encode = {c: i for i, c in enumerate(classes)}
    actual = sum(r["true_class"] == r["predicted_class"] for r in predictions)
    rng = np.random.default_rng(seed)
    correct = np.zeros(repetitions, dtype=np.int64)
    for signer in sorted({r["signer_id"] for r in predictions}):
        rows = [r for r in predictions if r["signer_id"] == signer]
        y = np.asarray([encode[r["true_class"]] for r in rows])
        p = np.asarray([encode[r["predicted_class"]] for r in rows])
        permutation = rng.random((repetitions, len(rows))).argsort(axis=1)
        correct += (y[permutation] == p).sum(axis=1)
    p_value = float(((correct >= actual).sum() + 1) / (repetitions + 1))
    return dict(result, validation_samples=len(predictions), correct=actual,
                uniform_chance=1/len(classes), null_mean=float(correct.mean()/len(predictions)),
                randomization_p_value=p_value, alpha=alpha, permutations=repetitions, passed=p_value >= alpha)


def choose_candidate(rows, margin):
    peak = max(r["averages"]["top1"] for r in rows)
    if peak < 0.05:
        raise RuntimeError("STOP: all CV candidates are below 5% Top-1")
    eligible = [r for r in rows if peak - r["averages"]["top1"] < margin]
    return min(eligible, key=lambda r: (r["folds"][0]["params"], -r["averages"]["top1"], r["name"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/e0_search.yaml")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    source = ROOT / args.config
    config = read_config(source)
    search = config.pop("search")
    candidates = search["candidates"]
    if (config["stage"] != "M2" or search["seed"] != 0 or search["final_seeds"] != [0, 1, 2]
            or not 1 <= len(candidates) <= 24 or len({c["name"] for c in candidates}) != len(candidates)):
        raise ValueError("Invalid P02 search plan")
    frozen_path = ROOT / "configs/backbone_v1.yaml"
    if frozen_path.exists():
        raise FileExistsError(frozen_path)
    out = output_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    (out / "search_plan.yaml").write_bytes(source.read_bytes())
    data = ProtocolData(config)

    leakage = deepcopy(config)
    leakage["training"]["shuffle_training_labels"] = True
    control = run_one(leakage, out / "leakage", data, seed=0)
    control = leakage_control(control, search["leakage_permutations"], 0, search["leakage_alpha"])
    write_json(out / "leakage_check.json", control)
    print(f"Leakage control: {control['correct']}/{control['validation_samples']}, "
          f"p={control['randomization_p_value']:.4f}", flush=True)
    if not control["passed"]:
        raise RuntimeError("STOP: shuffled-label leakage control above chance")

    scores, configurations = [], {}
    for trial in candidates:
        name = trial["name"]
        candidate = deepcopy(config)
        candidate["model"].update(trial["model"])
        candidate["augmentation"].update(trial.get("augmentation", {}))
        configurations[name] = candidate
        result = run_cv(candidate, out / "search" / name, data, seed=0)
        scores.append(dict(result, name=name, model=candidate["model"], augmentation=candidate["augmentation"]))
    write_json(out / "search_results.json", scores)
    if not any(r["final_train_top1"] - r["initial_train_top1"] >= 0.10 and
               r["final_train_loss"] < r["initial_train_loss"] for trial in scores for r in trial["folds"]):
        raise RuntimeError("STOP: training accuracy never rose by 10 percentage points with a lower loss")
    selected = choose_candidate(scores, search["tie_margin"])
    frozen = configurations[selected["name"]]
    frozen.update(frozen=True, training_seeds=search["final_seeds"], selection={
        "name": selected["name"], "cv_mean_top1": selected["averages"]["top1"], "seed": 0,
        "tie_margin": search["tie_margin"], "search_results": (out / "search_results.json").relative_to(ROOT).as_posix(),
    })
    with frozen_path.open("x", encoding="utf-8") as f:
        yaml.safe_dump(frozen, f, sort_keys=False, allow_unicode=True)
    print(f"Frozen {selected['name']} at CV Top-1 {selected['averages']['top1']:.2%}", flush=True)

    final_runs = []
    for seed in search["final_seeds"]:
        final_runs.append(run_one(frozen, out / "fixed_val" / f"seed_{seed}", data, seed=seed))
        final_runs.extend(run_cv(frozen, out / "cv" / f"seed_{seed}", data, seed)["folds"])
    write_json(out / "final_runs.json", final_runs)
    measured = [json.loads((ROOT / r["metrics"]).read_text(encoding="utf-8")) for r in final_runs]
    write_json(out / "summary.json", summarize(measured))
    write_json(out / "completion.json", dict(frozen_backbone_sha256=sha(frozen_path), final_runs=len(final_runs),
                                             candidate_configs=len(scores), evaluated_split="val"))


if __name__ == "__main__":
    main()

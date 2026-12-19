"""Cross-check the tracked split and result tables with the Python standard library."""
import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments/results"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y, label):
    check(math.isclose(float(x), float(y), abs_tol=1e-9), f"{label}: {x} vs {y}")


def check_split(vocab, words, expected_frames):
    base = ROOT / "data/splits/protocol_v1" / vocab
    classes = {r["class_id"] for r in rows(base / "vocabulary.csv")}
    check(len(classes) == words, vocab)
    roles = {"train": {"01", "02", "03", "04", "05", "09"},
             "val": {"08", "10"}, "test": {"06", "07"}}
    ids, frames = {}, 0
    for role, expected in roles.items():
        part = rows(base / (role + ".csv"))
        ids[role] = {r["sample_id"] for r in part}
        target = {f"Participant_{s}/front/{c}" for s in expected for c in classes}
        check(ids[role] == target and len(part) == len(target), (vocab, role))
        for r in part:
            check(r["sample_id"] == r["signer_id"] + "/front/" + r["class_id"], r["sample_id"])
            frames += int(r["frames"])
    check(frames == expected_frames, vocab + " frame count")
    cv = rows(base / "cv_groups.csv")
    check({r["sample_id"] for r in cv} == ids["train"] | ids["val"], vocab + " CV roster")
    check(len(cv) == words * 8, vocab + " repeated CV sample")
    folds = defaultdict(set)
    for r in cv:
        check(r["sample_id"].split("/")[0] == r["signer_id"], r["sample_id"])
        folds[r["signer_id"]].add(r["validation_fold"])
    check(all(len(f) == 1 for f in folds.values()), vocab + " signer in multiple folds")
    check(Counter(next(iter(f)) for f in folds.values()) == Counter("11223344"), vocab)
    print(f"{vocab}: {words} classes, 10 signers, {frames} frames, 4 disjoint validation groups")
    return classes


def check_formal(classes):
    base = RESULTS / "formal"
    scores = rows(base / "scores.csv")
    index = {(r["vocab"], r["method"], r["split"]): r for r in scores}
    check(len(index) == len(scores) == 48, "formal results")
    for vocab, labels in classes.items():
        for model in ("e0", "e1", "e3", "e4_g4", "e5", "e6", "e7", "e8"):
            for split in ("cv", "fixed_val", "test"):
                r = index[vocab, model, split]
                check(int(r["seeds"]) == 3 and 0 <= float(r["top1"]) <= float(r["top5"]) <= 1, r)
            matrix = rows(base / "analysis" / f"{vocab}_{model}_confusion.csv")
            check(len(matrix) == len(labels) and {r["true_class"] for r in matrix} == labels, model)
            check(all(sum(int(r[k]) for k in labels) == 6 for r in matrix), model)
            hits = sum(int(r[r["true_class"]]) for r in matrix)
            close(hits / (6 * len(labels)), index[vocab, model, "test"]["top1"], model)
    print("M6: 16 pooled test matrices match the 3-seed Top-1 scores")
    return index


def check_windows(index):
    base = RESULTS / "temporal/summary"
    runs = rows(base / "runs.csv")
    groups = defaultdict(dict)
    for r in runs:
        groups[r["method"]][int(r["seed"]), int(r["fold"])] = r
    expected = {(s, f) for s in range(3) for f in range(1, 5)}
    summary = rows(base / "accuracy.csv")
    check(len(runs) == 132 and len(summary) == len(groups) == 11, "temporal grid")
    check({r["method"] for r in summary} == set(groups), "missing summary")
    for row in summary:
        name = row["method"]
        check(set(groups[name]) == expected, name)
        for metric in ("top1", "top5"):
            avg = mean(float(r[metric]) for r in groups[name].values())
            close(avg, row[metric], name)
            if name.endswith("_full"):
                close(avg, index["V2", name[:2], "cv"][metric], name)
    for model, high, low in (("e6", "height", "full"), ("e7", "height", "full"),
                             ("e8", "height", "full"), ("e7", "stop", "full"),
                             ("e8", "stop", "full"), ("e7", "height", "center")):
        label = f"{model}_{high}-{low}"
        diff = {k: 100 * (float(groups[model+"_"+high][k]["top1"]) -
                          float(groups[model+"_"+low][k]["top1"])) for k in expected}
        stored = [r for r in rows(base / "paired.csv") if r["contrast"] == label]
        check(len(stored) == 12 and {(int(r["seed"]), int(r["fold"])) for r in stored} == expected, label)
        for r in stored:
            close(diff[int(r["seed"]), int(r["fold"])], r["pp"], label)
        print(f"{label}: {mean(diff.values()):+.3f} pp")


if __name__ == "__main__":
    cohorts = {"V1": check_split("V1", 47, 7497), "V2": check_split("V2", 200, 32812)}
    check(cohorts["V1"] < cohorts["V2"], "vocabulary nesting")
    check_windows(check_formal(cohorts))
    print("OK: tracked results only. No training or holdout evaluation.")

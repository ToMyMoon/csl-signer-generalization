"""Recompute corrected Route 2 results from published aggregate tables only."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.verify_shared_results import RESULTS, check, close, rows

COMPLETE = RESULTS / "route2_complete"
IDENTITY = RESULTS / "route2_identity"
FOLDS = set(product("012", "1234"))


def group(table, *fields):
    groups = defaultdict(list)
    for row in table:
        groups[tuple(row[f] for f in fields)].append(row)
    return groups


def total(records, field):
    return sum(int(r[field]) for r in records)


def unique(records, *fields):
    index = group(records, *fields)
    check(all(len(v) == 1 for v in index.values()), f"Duplicate key for {fields}")
    return {key: value[0] for key, value in index.items()}


def verify_words():
    current = rows(COMPLETE / "runs.csv")
    old = rows(COMPLETE / "historical.csv")
    check((len(current), len(old)) == (120, 36), "Unexpected run counts")
    runs = group(current + old, "condition")
    scores = unique(rows(COMPLETE / "accuracy.csv"), "condition")
    check(set(scores) == set(runs) and len(scores) == 13, "Missing model")
    matrix = group(rows(COMPLETE / "confusion_sparse.csv"), "condition")
    classes = group(rows(COMPLETE / "per_class.csv"), "condition")
    people = group(rows(COMPLETE / "per_signer.csv"), "condition")
    paired = {}
    for (method,), records in runs.items():
        cells = unique(records, "seed", "fold")
        check(set(cells) == FOLDS, f"{method}: incomplete CV")
        paired[method] = {k: int(r["hits"]) for k, r in cells.items()}
        overall = scores[method,]
        for row in records:
            close(400 * float(row["top1"]), row["hits"], method)
            check(0 <= float(row["top1"]) <= float(row["top5"]) <= 1, method)
        for key, sd in (("top1", "sd"), ("top5", "top5_sd")):
            by_seed = [mean(float(cells[s, f][key]) for f in "1234") for s in "012"]
            close(mean(by_seed), overall[key], method)
            close(stdev(by_seed), overall[sd], method)
        hits = total(records, "hits")
        check(hits == int(overall["hits"]) == total(people[method,], "hits"), method)
        check(len(unique(people[method,], "signer")) == 8 and total(people[method,], "n") == 4800, method)
        counts = Counter()
        diag = Counter()
        for r in matrix[method,]:
            counts[r["truth"]] += int(r["count"])
            if r["truth"] == r["prediction"]:
                diag[r["truth"]] += int(r["count"])
        check(len(counts) == 200 and set(counts.values()) == {24} and sum(diag.values()) == hits, method)
        check(len(unique(classes[method,], "class_id")) == 200, method)
        for r in classes[method,]:
            check(r["class_id"] in counts and diag[r["class_id"]] == int(r["hits"]), method)
    for r in rows(COMPLETE / "contrasts.csv"):
        diff = [paired[r["a"]][k] - paired[r["b"]][k] for k in FOLDS]
        close(sum(diff) / 48, r["delta_pp"], r["a"])
        check(sum(diff) == int(r["net"]) == int(r["changed_to_correct"]) - int(r["changed_to_error"]), r["a"])
        outcomes = Counter((d > 0) - (d < 0) for d in diff)
        check("/".join(str(outcomes[x]) for x in (1, 0, -1)) == r["wins_ties_losses"], r["a"])
    for m in ("s7_full_e3", "s7_full_e4_g4", "s7_full_e6", "s7_full_e7", "s7_full_e8"):
        print(f"{m}: {sum(paired[m].values())}/4800")
    return unique(current, "condition", "seed", "fold")


def verify_identity():
    probes = rows(IDENTITY / "probes.csv")
    primary = group([r for r in probes if r["split"] == "0"], "method", "level", "probe")
    summary = unique(rows(IDENTITY / "identity.csv"), "method", "level", "probe")
    check(set(summary) == set(primary), "Incomplete identity table")
    for key, records in primary.items():
        expected = FOLDS if key[1] != "control" else set(product(["-1"], "1234"))
        check(set(unique(records, "seed", "fold")) == expected, key)
        for r in records:
            check(int(r["n"]) == 400, key)
            close(int(r["hits"]) / 400, r["accuracy"], key)
            close((float(r["person_a"]) + float(r["person_b"])) / 2, r["accuracy"], key)
        close(total(records, "hits") / total(records, "n"), summary[key]["accuracy"], key)
        for f in "1234":
            close(mean(float(r["accuracy"]) for r in records if r["fold"] == f), summary[key]["fold" + f], key)
    for r in rows(IDENTITY / "probe_deltas.csv"):
        a = summary[r["method"], r["layer"], r["probe"]]
        b = summary[r["other"], r["reference"], r["probe"]]
        close((float(a["accuracy"]) - float(b["accuracy"])) * 100, r["primary_pp"], r["method"])
    matched = group(rows(IDENTITY / "common_mask_runs.csv"), "method", "mode", "probe")
    for r in rows(IDENTITY / "common_mask.csv"):
        subset = matched[r["method"], r["mode"], r["probe"]]
        rates = {s: total(part, "hits") / total(part, "n") for (s,), part in group(subset, "split").items()}
        check(len(rates) == 5, r["method"])
        close(rates["0"], r["accuracy"], "common mask")
        close(mean(rates.values()), r["repeated_mean"], "common mask")
    for level in ("mean", "pooled", "reset_pooled"):
        row = summary["s7_full_e7", level, "linear"]
        print(f"E7 ID {level}: {row['hits']}/{row['n']}")


def verify_interventions(runs):
    folds = group(rows(IDENTITY / "cohort.csv"), "fold")
    check(set(folds) == {(f,) for f in "1234"}, "Word selection missing")
    for part in folds.values():
        check(len(unique(part, "word_id")) == 200 and total(part, "selected") == 50, "Word groups")
    decisions = group(rows(IDENTITY / "words.csv"), "method", "seed", "fold")
    check(set(decisions) == set(runs), "Word groups missing")
    for key, part in decisions.items():
        check(total(part, "hits") == int(runs[key]["hits"]) and total(part, "n") == 400, key)
    words = group(rows(IDENTITY / "words.csv"), "method", "subset")
    for r in rows(IDENTITY / "word_summary.csv"):
        part = words[r["method"], r["subset"]]
        check(total(part, "n") == (1200 if r["subset"] == "selected" else 3600), r["method"])
        for field, metric in [("hits", "top1"), ("hits5", "top5")]:
            close(total(part, field) / total(part, "n"), r[metric], metric)
    for raw, summary, plus, minus in [("recognition", "effects", "gained", "lost"),
                                       ("torso_runs", "torso", "gains", "losses")]:
        data = group(rows(IDENTITY / (raw + ".csv")), "method", "mode")
        results = unique(rows(IDENTITY / (summary + ".csv")), "method", "mode")
        check(set(data) == set(results), summary)
        for key, part in data.items():
            row = results[key]
            check(len(part) == 24 and total(part, "n") == 4800, key)
            close(total(part, "hits") / 4800, row["top1"], key)
            close((total(part, plus) - total(part, minus)) / 48, row["delta_pp"], key)
            check(total(part, "flips") == int(row["flips"]), key)
            for (s, f), pair in group(part, "seed", "fold").items():
                expected = int(runs[key[0], s, f]["hits"])
                check(total(pair, "hits") - expected == total(pair, plus) - total(pair, minus), key)


if __name__ == "__main__":
    verification = verify_words()
    verify_identity()
    verify_interventions(verification)
    print("OK: 120 corrected runs, identity probes and interventions. Published tables only.")

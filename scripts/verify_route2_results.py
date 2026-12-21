"""Stdlib-only verification of all 180 Route 2 runs, condition summaries, and paired contrasts.

Can be executed on a pure Git checkout without raw data, checkpoints, or third-party dependencies:
    python scripts/verify_route2_results.py
"""
import csv
from itertools import product
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROUTE2 = ROOT / "experiments/results/route2"
TEMPORAL = ROOT / "experiments/results/temporal/summary/runs.csv"


def mean(xs):
    return sum(xs) / len(xs)


def sample_sd(xs):
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main():
    runs = {}
    with TEMPORAL.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            runs[(r["method"], int(r["seed"]), int(r["fold"]))] = (float(r["top1"]), float(r["top5"]))

    new_count = 0
    with (ROUTE2 / "runs_180.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key = (r["condition"], int(r["seed"]), int(r["fold"]))
            if key in runs:
                raise ValueError(f"Duplicate run key: {key}")
            runs[key] = (float(r["top1"]), float(r["top5"]))
            new_count += 1
    if new_count != 180:
        raise ValueError(f"Expected 180 Route 2 runs, found {new_count}")

    with (ROUTE2 / "all_conditions.csv").open(encoding="utf-8-sig") as f:
        cond_rows = list(csv.DictReader(f))
    for row in cond_rows:
        c = row["condition"]
        s_t1 = [mean([runs[(c, s, fl)][0] for fl in (1, 2, 3, 4)]) * 100 for s in (0, 1, 2)]
        s_t5 = [mean([runs[(c, s, fl)][1] for fl in (1, 2, 3, 4)]) * 100 for s in (0, 1, 2)]
        if round(mean(s_t1), 2) != float(row["top1_mean"]) or round(sample_sd(s_t1), 2) != float(row["top1_sd"]):
            raise ValueError(f"Top-1 summary mismatch for {c}")
        if round(mean(s_t5), 2) != float(row["top5_mean"]) or round(sample_sd(s_t5), 2) != float(row["top5_sd"]):
            raise ValueError(f"Top-5 summary mismatch for {c}")

    with (ROUTE2 / "key_contrasts.csv").open(encoding="utf-8-sig") as f:
        contrast_rows = list(csv.DictReader(f))
    for row in contrast_rows:
        a, b = [x.strip() for x in row["pair"].split("-")]
        diffs = [(runs[(a, s, fl)][0] - runs[(b, s, fl)][0]) * 100
                 for s, fl in product((0, 1, 2), (1, 2, 3, 4))]
        if round(mean(diffs), 2) != float(row["diff_pp"]):
            raise ValueError(f"Contrast diff mismatch for {row['pair']}")
        pos = sum(1 for d in diffs if d > 1e-12)
        tie = sum(1 for d in diffs if abs(d) <= 1e-12)
        neg = sum(1 for d in diffs if d < -1e-12)
        if f"{pos}/{tie}/{neg}" != row["pos_tie_neg"]:
            raise ValueError(f"Win/tie/loss count mismatch for {row['pair']}")

    print(f"Route 2: {new_count}/180 new runs verified across 15 new conditions")
    print(f"Summaries: {len(cond_rows)} conditions and {len(contrast_rows)} paired contrasts exact")
    print("Key milestones:")
    for name in ("boundary_const30", "e8_sym001_height", "e8_attn", "s7_full_noregion", "s7_full_e6", "s7_full_e7"):
        r = next(x for x in cond_rows if x["condition"] == name)
        print(f"  {name:20s}: Top-1 = {r['top1_mean']}% ± {r['top1_sd']}% | Top-5 = {r['top5_mean']}%")
    print("OK: tracked CSV tables only. Zero holdout access.")


if __name__ == "__main__":
    main()

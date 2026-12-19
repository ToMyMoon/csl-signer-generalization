"""Summarize fixed-val and cross-validation GRU metrics by seed, fold, and signer."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.training.baseline import confusion_pairs, output_path
from src.training.sanity import write_json


METRICS = ("top1", "top5", "macro_per_class_top1")


def describe(values):
    return dict(n=len(values), mean=statistics.mean(values),
                sd=statistics.stdev(values) if len(values) > 1 else 0.0)


def metrics_for(rows):
    return {key: describe([r[key] for r in rows]) for key in METRICS}


def summarize(rows):
    scope = {r["split"] for r in rows}
    vocabularies = {r["vocabulary"] for r in rows}
    if scope != {"val"} or len(vocabularies) != 1:
        raise ValueError("Expect validation results from one vocabulary")
    ids = rows[0]["class_order"]
    labels = {r["class_id"]: r["label"] for r in rows[0]["per_class"]}
    result = {}
    seen = set()
    for row in rows:
        key = (row["fold"], row["seed"])
        if key in seen or row["class_order"] != ids:
            raise ValueError("Duplicate fold/seed or incompatible classes")
        seen.add(key)
    for mode, subset in (("fixed_val", [r for r in rows if r["fold"] is None]),
                         ("cv", [r for r in rows if r["fold"] is not None])):
        if not subset:
            continue
        by_seed, by_fold, by_signer, by_class = (defaultdict(list) for _ in range(4))
        for row in subset:
            by_seed[row["seed"]].append(row)
            by_fold[row["fold"]].append(row)
            for p in row["per_signer"]:
                by_signer[p["signer_id"]].append(p)
            for c in row["per_class"]:
                by_class[c["class_id"]].append(c["top1"])
        if mode == "cv" and any({r["fold"] for r in fold_rows} != {1, 2, 3, 4} for fold_rows in by_seed.values()):
            raise ValueError("Each CV seed must include all four folds")
        seed_means = {seed: {k: describe([r[k] for r in rs])["mean"] for k in METRICS}
                      for seed, rs in sorted(by_seed.items())}
        pairs = confusion_pairs(np.sum([r["confusion_matrix"] for r in subset], axis=0), ids, labels)
        result[mode] = dict(across_runs=metrics_for(subset),
                            across_seed_means=metrics_for(list(seed_means.values())), by_seed=seed_means,
                            by_fold={f: metrics_for(rs) for f, rs in sorted(by_fold.items())} if mode == "cv" else {},
                            by_signer={sid: {m: describe([p[m] for p in ps]) for m in ("top1", "top5")}
                                       for sid, ps in sorted(by_signer.items())},
                            per_class={c: dict(gloss=labels[c], **describe(v)) for c, v in sorted(by_class.items())},
                            top_confusion_pairs=pairs[:10])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-index", required=True, help="JSON list with one metrics path per run")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    index = json.loads((ROOT / args.run_index).read_text(encoding="utf-8"))
    rows = [json.loads((ROOT / r["metrics"]).read_text(encoding="utf-8")) for r in index]
    result = summarize(rows)
    write_json(output_path(args.output), result)
    for name, stats in result.items():
        print(name, stats["across_seed_means"])


if __name__ == "__main__":
    main()

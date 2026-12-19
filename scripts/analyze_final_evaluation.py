"""Aggregate completed M6 results, paired comparisons, and numeric error analysis."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.final_development_analysis import read_development
from scripts.run_final_evaluation import METHODS, SEEDS, check_metric, read_json, run_key
from scripts.summarize_baseline import describe, metrics_for, summarize
from src.training.baseline import ProtocolData, confusion_pairs, output_path, read_config, write_csv
from src.training.final_protocol import load_freeze, relative
from src.training.sanity import sha, write_json


TEST_SIGNERS = {"Participant_06", "Participant_07"}


def read_holdout(frozen, out):
    metrics, predictions = defaultdict(dict), defaultdict(dict)
    receipts = out/"holdout_receipts"
    if {p.stem for p in receipts.glob("*.json")} != set(frozen["holdout"]):
        raise ValueError("Held-out evaluation receipts do not match the roster")
    if read_json(out/"holdout_timing.json")["evaluations"] != len(frozen["holdout"]):
        raise ValueError("Holdout was interrupted")
    for key, record in frozen["holdout"].items():
        folder = ROOT/record["output"]
        metric = read_json(folder/"metrics.json")
        predictions_list = read_json(folder/"predictions.json")
        vocab, method, seed = (record[k] for k in ("vocabulary", "method", "seed"))
        check_metric(metric, vocab, seed, None, "test")
        receipt = read_json(receipts/f"{key}.json")
        if (receipt["id"] != key or receipt["checkpoint_sha256"] != metric["checkpoint_sha256"]
                or sha(ROOT/record["checkpoint"]) != metric["checkpoint_sha256"]):
            raise ValueError(f"Holdout receipt/checkpoint mismatch: {key}")
        if set(metric["selection"]["signers"]) != TEST_SIGNERS or list(folder.glob("*.png")):
            raise ValueError(f"Unexpected test signers or visualization: {key}")
        if len(predictions_list) != metric["samples"]:
            raise ValueError(f"Prediction count mismatch: {key}")
        metrics[vocab][method, seed] = metric
        predictions[vocab][method, seed] = predictions_list
    return metrics, predictions


def matched_predictions(rows):
    reference = None
    correct = {}
    for key, values in rows.items():
        ordered = sorted(values, key=lambda x:x["sample_id"])
        truth = [(r["sample_id"], r["signer_id"], r["true_class"]) for r in ordered]
        if len({item[0] for item in truth}) != len(ordered):
            raise ValueError("Duplicate prediction ID")
        if reference is None:
            reference = truth
        if truth != reference:
            raise ValueError("The paired comparison requires the same sequences and labels")
        correct[key] = np.array([r["true_class"] == r["predicted_class"] for r in ordered], dtype=float)
    return [r[0] for r in reference], correct


def bootstrap(delta, draws):
    sampled = delta[draws].mean(axis=1)
    lo, hi = np.percentile(sampled, [2.5, 97.5]).tolist()
    return dict(mean=float(delta.mean()), lower=lo, upper=hi,
                conclusion=("未见可靠差异" if lo <= 0 <= hi else "差值为正" if lo > 0 else "差值为负"))


def test_comparisons(correct, contrasts, plan):
    n = len(next(iter(correct.values())))
    draws = np.random.default_rng(plan["seed"]).integers(n, size=(plan["draws"], n))
    results = {}
    for a, b in contrasts:
        delta = np.stack([correct[a, seed]-correct[b, seed] for seed in SEEDS]).mean(axis=0)
        results[f"{a}-{b}"] = bootstrap(delta, draws)
    return results


def cv_comparisons(rows, contrasts):
    results = {}
    for a, b in contrasts:
        values = [rows[run_key(a, seed, fold)]["top1"]-rows[run_key(b, seed, fold)]["top1"]
                  for seed in SEEDS for fold in (1, 2, 3, 4)]
        results[f"{a}-{b}"] = dict(**describe(values), positive=sum(v > 0 for v in values),
                                  tied=sum(v == 0 for v in values), pairs=values)
    return results


def test_summary(rows, labels, out, vocab, method):
    stats = metrics_for(rows)
    ids = rows[0]["class_order"]
    matrix = np.sum([r["confusion_matrix"] for r in rows], axis=0)
    pairs = confusion_pairs(matrix, ids, labels)
    write_csv(out/f"{vocab}_{method}_confusion.csv", ["true_class", *ids],
              ([c, *row] for c, row in zip(ids, matrix.tolist())))
    return dict(
        **stats, n_sequences=rows[0]["samples"],
        by_signer={signer:{k:describe([p[k] for r in rows for p in r["per_signer"] if p["signer_id"] == signer])
                           for k in ("top1", "top5")} for signer in sorted(TEST_SIGNERS)},
        per_class={cid:dict(gloss=labels[cid], **describe(
            [r["per_class"][i]["top1"] for r in rows])) for i, cid in enumerate(ids)},
        top_confusion_pairs=pairs[:15],
    ), matrix


def missing_hand_bins(out, plan, data, all_predictions):
    labels = ("<10%", "10%–<30%", ">=30%")
    low, high = plan["missing_both_hands_edges"]
    tables, populations = {}, {}
    csv_rows = []
    for split in ("val", "test"):
        samples, info = data.samples(None, split)
        missing = {}
        frame_total = zero_total = 0
        for sample in samples:
            both_missing = ~sample["hand_mask"].any(axis=(-2, -1))
            missing[sample["sample_id"]] = float(both_missing.mean())
            zero_total += int(both_missing.sum())
            frame_total += len(both_missing)
        populations[split] = dict(sequences=len(samples), frame_fraction=zero_total/frame_total,
                                  frames=frame_total, missing_frames=zero_total, signers=info["signers"])
        ids, correct = matched_predictions(all_predictions[split])
        if set(ids) != set(missing):
            raise ValueError("Predictions and missing-hand summaries do not align")
        bins = np.digitize(np.array([missing[s] for s in ids]), [low, high])
        tables[split] = {}
        for method in METHODS:
            stats = {}
            for i, label in enumerate(labels):
                selected = bins == i
                n = int(selected.sum())
                scores = [float(correct[method, seed][selected].mean()) for seed in SEEDS] if n else []
                stats[label] = dict(n_sequences=n, metrics=describe(scores) if n else None)
                csv_rows.append([split, method, label, n, *([describe(scores)[k] for k in ("mean", "sd")] if n else ["", ""])])
            tables[split][method] = stats
    write_csv(out/"missing_both_hands.csv", ["split", "method", "bin", "n_sequences", "top1", "sd"], csv_rows)
    standardized = {}
    for method in METHODS:
        val, test = (tables[split][method] for split in ("val", "test"))
        if any(val[k]["n_sequences"] and not test[k]["n_sequences"] for k in labels):
            continue
        actual = sum(test[k]["metrics"]["mean"]*test[k]["n_sequences"] for k in labels if test[k]["n_sequences"])
        reweighted = sum(test[k]["metrics"]["mean"]*val[k]["n_sequences"] for k in labels if val[k]["n_sequences"])
        actual /= populations["test"]["sequences"]
        reweighted /= populations["val"]["sequences"]
        standardized[method] = dict(actual_test=actual, test_with_val_mix=reweighted,
                                    difference=reweighted-actual)
    return dict(populations=populations, bins=tables, reweighted_test=standardized)


def pair_analysis(out, ids, labels, e1, e8, coverage):
    def dominant(c):
        observed = {k:v for k, v in coverage["per_class"][c].items() if k != "neutral_space"}
        peak = max(observed.values())
        return [k for k, v in observed.items() if v == peak and peak >= 3], peak

    index = {c:i for i, c in enumerate(ids)}
    result = []
    for pair in confusion_pairs(e1+e8, ids, labels)[:15]:
        a, b = (pair[k] for k in ("class_a", "class_b"))
        i, j = index[a], index[b]
        regions_a, count_a = dominant(a)
        regions_b, count_b = dominant(b)
        same = len(regions_a) == len(regions_b) == 1 and regions_a == regions_b
        e1_count, e8_count = (int(mat[i, j]+mat[j, i]) for mat in (e1, e8))
        if same:
            category = "位置相近候选"
        elif len(regions_a) == len(regions_b) == 1 and e1_count:
            category = "手形相近候选"
        else:
            category = "证据不足"
        result.append(dict(**pair, e1=e1_count, e8=e8_count, region_a="/".join(regions_a),
                           region_b="/".join(regions_b), region_a_frames=count_a,
                           region_b_frames=count_b, category=category))
    fields = list(result[0])
    write_csv(out/"v2_top15_pairs.csv", fields, ([r[k] for k in fields] for r in result))
    return result


def analyze(frozen, out):
    development = read_development(frozen, out)
    holdout, predictions = read_holdout(frozen, out)
    analysis_dir = out/"analysis"
    analysis_dir.mkdir()
    combined, matrices, test_pairs = {}, {}, {}
    gaps = []
    for vocab, index in development.items():
        metrics = {key:read_json(ROOT/r["last_metrics"]) for key, r in index.items()}
        combined[vocab] = {}
        for method in METHODS:
            val = summarize([metrics[k] for k, r in index.items() if r["method"] == method])
            rows = [holdout[vocab][method, seed] for seed in SEEDS]
            labels = {r["class_id"]:r["label"] for r in rows[0]["per_class"]}
            test, matrices[vocab, method] = test_summary(rows, labels, analysis_dir, vocab, method)
            gap = test["top1"]["mean"]-val["fixed_val"]["across_seed_means"]["top1"]["mean"]
            gaps.append([vocab, method, gap])
            combined[vocab][method] = dict(**val, test=test, test_minus_val=gap)
        _, paired = matched_predictions(predictions[vocab])
        test_pairs[vocab] = test_comparisons(paired, frozen["contrasts"], frozen["bootstrap"])
        for pair, item in test_pairs[vocab].items():
            a, b = pair.split("-")
            expected = combined[vocab][a]["test"]["top1"]["mean"]-combined[vocab][b]["test"]["top1"]["mean"]
            if not np.isclose(item["mean"], expected):
                raise ValueError("Paired contrast and test metrics disagree")
        if vocab == "V2":
            cv = cv_comparisons(metrics, frozen["contrasts"])
    write_csv(analysis_dir/"val_test_gap.csv", ["vocabulary", "method", "test_minus_fixed_val"], gaps)
    v2 = development["V2"]
    val = {(m, seed):read_json((ROOT/v2[run_key(m, seed, None)]["last_metrics"]).parent/"predictions.json")
           for m in METHODS for seed in SEEDS}
    data = ProtocolData(read_config(ROOT/v2[run_key("e1", 0, None)]["config"]))
    missing = missing_hand_bins(analysis_dir, frozen, data, {"val":val, "test":predictions["V2"]})
    coverage = read_json(out/"training_region_coverage.json")
    pairs = pair_analysis(analysis_dir, data.classes, data.labels, matrices["V2", "e1"], matrices["V2", "e8"], coverage)
    write_json(out/"summary.json", dict(results=combined, test_contrasts=test_pairs, v2_cv_contrasts=cv,
                                       missing_both_hands=missing, v2_top15_pairs=pairs))
    print("Verified holdout metrics, paired contrasts, and numerical errors saved", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    out = output_path(args.output_dir)
    frozen = load_freeze()
    if relative(out) != frozen["output_dir"]:
        raise ValueError("Use the frozen output directory")
    analyze(frozen, out)


if __name__ == "__main__":
    main()

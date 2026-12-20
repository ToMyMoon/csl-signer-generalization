"""Generate unified summary CSVs, paired statistics, word/signer breakdowns, and figures for Steps 1–3.

Reads completed development results from:
  - outputs/temporal_regions_study_v2/summary/runs.csv
  - outputs/team_runs/step1_mechanism_v2/
  - outputs/team_runs/step2_attention_v2/
  - outputs/team_runs/step3_boost_v2/
Writes consolidated tables, report markdown, and publication-grade figures to outputs/team_runs/final_summary/.
"""
import csv
from itertools import product
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.temporal_inputs import read_json, write_json

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_all_runs():
    runs = {}
    prior_csv = ROOT / "outputs/temporal_regions_study_v2/summary/runs.csv"
    with prior_csv.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            runs[(r["method"], int(r["seed"]), int(r["fold"]))] = dict(
                top1=float(r["top1"]), top5=float(r["top5"]), stroke_attn=None, asym=None
            )

    stage_dirs = [
        (ROOT / "outputs/team_runs/step1_mechanism_v2", [
            "shape_zero30", "boundary_const30", "e7_neutral_fill",
            "e7_full_flag", "e8_sym001_height", "e7_height_winpool",
        ]),
        (ROOT / "outputs/team_runs/step2_attention_v2", [
            "e6_attn", "e7_attn", "e8_sym001_attn", "e8_attn",
        ]),
        (ROOT / "outputs/team_runs/step3_boost_v2", [
            "s7_motion_stdgru_e8", "s7_full_noregion", "s7_full_e6", "s7_full_e7", "s7_full_e8",
        ]),
    ]
    per_class_correct = {}
    per_signer_acc = {}
    new_run_rows = []

    for stage_tag, (folder, conds) in zip(("step1", "step2", "step3"), stage_dirs):
        for cond in conds:
            cls_tot = {}
            sig_tot = {}
            for s, f in product((0, 1, 2), (1, 2, 3, 4)):
                p = folder / f"{cond}_s{s}_f{f}/result.json"
                if not p.exists():
                    continue
                d = read_json(p)
                runs[(cond, s, f)] = dict(
                    top1=float(d["top1"]),
                    top5=float(d["top5"]),
                    stroke_attn=d.get("stroke_attention_mass"),
                    asym=d.get("mean_paired_asymmetry_l2"),
                )
                new_run_rows.append(dict(
                    stage=stage_tag,
                    condition=cond,
                    seed=s,
                    fold=f,
                    top1=round(float(d["top1"]), 6),
                    top5=round(float(d["top5"]), 6),
                    ce=round(float(d["ce"]), 6),
                    stroke_attn="" if d.get("stroke_attention_mass") is None else round(float(d["stroke_attention_mass"]), 6),
                    asym_l2="" if d.get("mean_paired_asymmetry_l2") is None else round(float(d["mean_paired_asymmetry_l2"]), 6),
                    seconds=round(float(d["seconds"]), 2),
                ))
                for c in d.get("per_class", []):
                    key = (c["class_id"], c["label"])
                    cls_tot[key] = cls_tot.get(key, 0.0) + float(c["top1"]) * int(c["samples"])
                for sg in d.get("per_signer", []):
                    sid = sg["signer_id"]
                    sig_tot.setdefault(sid, []).append(float(sg["top1"]) * 100)
            if cls_tot:
                per_class_correct[cond] = {k: int(round(v)) for k, v in cls_tot.items()}
            if sig_tot:
                per_signer_acc[cond] = {sid: round(float(np.mean(vals)), 2) for sid, vals in sorted(sig_tot.items())}

    # Also read baseline e7_full and e7_height per_class from temporal_regions_study_v2/summary/per_class.csv
    prior_cls_csv = ROOT / "outputs/temporal_regions_study_v2/summary/per_class.csv"
    if prior_cls_csv.exists():
        with prior_cls_csv.open(encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            rows = list(reader)
            if rows and "class_id" in fields:
                for m in ("e6_full", "e7_full", "e8_full", "e7_height"):
                    if f"{m}_correct" in fields:
                        per_class_correct[m] = {
                            (r["class_id"], r.get("gloss") or r.get("label", "")): int(float(r[f"{m}_correct"]))
                            for r in rows
                        }

    return runs, per_class_correct, per_signer_acc, new_run_rows


def condition_stats(runs: dict, cond: str):
    seeds, folds = (0, 1, 2), (1, 2, 3, 4)
    if not all((cond, s, f) in runs for s, f in product(seeds, folds)):
        return None
    s_t1 = [np.mean([runs[(cond, s, f)]["top1"] for f in folds]) * 100 for s in seeds]
    s_t5 = [np.mean([runs[(cond, s, f)]["top5"] for f in folds]) * 100 for s in seeds]
    attns = [runs[(cond, s, f)]["stroke_attn"] for s, f in product(seeds, folds)
             if runs[(cond, s, f)]["stroke_attn"] is not None]
    asyms = [runs[(cond, s, f)]["asym"] for s, f in product(seeds, folds)
             if runs[(cond, s, f)]["asym"] is not None]
    all_12_t1 = [runs[(cond, s, f)]["top1"] * 100 for s, f in product(seeds, folds)]
    return dict(
        condition=cond,
        top1_mean=round(float(np.mean(s_t1)), 2),
        top1_sd=round(float(np.std(s_t1, ddof=1)), 2),
        top5_mean=round(float(np.mean(s_t5)), 2),
        top5_sd=round(float(np.std(s_t5, ddof=1)), 2),
        max_fold_top1=round(float(np.max(all_12_t1)), 2),
        stroke_attn_pct=round(float(np.mean(attns)) * 100, 2) if attns else "",
        asym_l2=round(float(np.mean(asyms)), 5) if asyms else "",
    )


def paired_diff(runs: dict, a: str, b: str):
    seeds, folds = (0, 1, 2), (1, 2, 3, 4)
    diffs = [(runs[(a, s, f)]["top1"] - runs[(b, s, f)]["top1"]) * 100 for s, f in product(seeds, folds)]
    seed_diffs = [
        round(float(np.mean([(runs[(a, s, f)]["top1"] - runs[(b, s, f)]["top1"]) * 100 for f in folds])), 2)
        for s in seeds
    ]
    pos = sum(1 for d in diffs if d > 1e-12)
    tie = sum(1 for d in diffs if abs(d) <= 1e-12)
    neg = sum(1 for d in diffs if d < -1e-12)
    return dict(
        pair=f"{a} - {b}",
        diff_pp=round(float(np.mean(diffs)), 2),
        sd_pp=round(float(np.std(diffs, ddof=1)), 2),
        seed0_pp=seed_diffs[0],
        seed1_pp=seed_diffs[1],
        seed2_pp=seed_diffs[2],
        pos_tie_neg=f"{pos}/{tie}/{neg}",
    )


def make_figures(stats_map: dict, out_dir: Path):
    # Figure 1: Full progression staircase
    items = [
        ("E0 原始图像坐标", 24.90, 1.59, "#9ca3af"),
        ("E1 局部归一化手形", 57.02, 0.60, "#64748b"),
        ("E6 固定语义区域\n(M6 全程等权)", stats_map["e6_full"]["top1_mean"], stats_map["e6_full"]["top1_sd"], "#60a5fa"),
        ("E8 软对称学习区域\n(M6 全程等权)", stats_map["e8_full"]["top1_mean"], stats_map["e8_full"]["top1_sd"], "#3b82f6"),
        ("Step 1 抬手窗口\n(E8 弱对称 / E7)", stats_map["e8_sym001_height"]["top1_mean"], stats_map["e8_sym001_height"]["top1_sd"], "#f59e0b"),
        ("Step 2 时间注意力\n(E8 无人工阈值)", stats_map["e8_attn"]["top1_mean"], stats_map["e8_attn"]["top1_sd"], "#10b981"),
        ("Step 3 五要素无区域\n(运动+朝向+双手)", stats_map["s7_full_noregion"]["top1_mean"], stats_map["s7_full_noregion"]["top1_sd"], "#8b5cf6"),
        ("Step 3 五要素完整版\n(+可学习身体区域 E7)", stats_map["s7_full_e7"]["top1_mean"], stats_map["s7_full_e7"]["top1_sd"], "#dc2626"),
    ]
    fig, ax = plt.subplots(figsize=(12.8, 5.6), dpi=180)
    labels = [x[0] for x in items]
    means = [x[1] for x in items]
    sds = [x[2] for x in items]
    colors = [x[3] for x in items]

    bars = ax.bar(range(len(items)), means, yerr=sds, capsize=4, color=colors, edgecolor="#1f2937", linewidth=0.8, width=0.60)
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("200 词跨手语者 4 折 Top-1 准确率 (%)", fontsize=11)
    ax.set_title("中国手语 200 词跨手语者识别完整演进：从 24.90% 到 71.73% (Top-5: 88.94%)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_ylim(0, 82)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, m, sd in zip(bars, means, sds):
        ax.text(bar.get_x() + bar.get_width() / 2, m + sd + 0.9, f"{m:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "route2_progression.png")
    plt.close(fig)

    # Figure 2: Side-by-side 3-panel ablation (Step 1 Mechanism | Step 2 Attention | Step 3 Five-Cue)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), dpi=180)

    # Panel A: Step 1 Mechanism
    p1 = [
        ("纯手形\n(198d)", "shape_zero30", "#94a3b8"),
        ("纯窗口边界\n(无区域)", "boundary_const30", "#cbd5e1"),
        ("E7 窗外\n填纯中性", "e7_neutral_fill", "#fcd34d"),
        ("E6 固定区\n抬手窗口", "e6_height", "#60a5fa"),
        ("E8(0.01)\n抬手窗口", "e8_sym001_height", "#f97316"),
        ("E7 学习区\n抬手窗口", "e7_height", "#ea580c"),
    ]
    ax = axes[0]
    m1 = [stats_map[k]["top1_mean"] for _, k, _ in p1]
    s1 = [stats_map[k]["top1_sd"] for _, k, _ in p1]
    b1 = ax.bar(range(len(p1)), m1, yerr=s1, capsize=3, color=[c for _, _, c in p1], edgecolor="#1f2937", width=0.62)
    ax.set_xticks(range(len(p1)))
    ax.set_xticklabels([n for n, _, _ in p1], fontsize=8.5)
    ax.set_ylim(53, 63.5)
    ax.set_title("Step 1：抬手窗口机制拆解", fontsize=11, fontweight="bold")
    ax.set_ylabel("4 折 Top-1 (%)", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v, sd in zip(b1, m1, s1):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.18, f"{v:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Panel B: Step 2 Temporal Attention
    p2 = [
        ("E6 全程\n等权池化", "e6_full", "#93c5fd"),
        ("E8 全程\n等权池化", "e8_full", "#60a5fa"),
        ("E7 注意力\n(无对称)", "e7_attn", "#6ee7b7"),
        ("E6 注意力\n(固定区域)", "e6_attn", "#34d399"),
        ("E8 注意力\n(软对称)", "e8_attn", "#059669"),
    ]
    ax = axes[1]
    m2 = [stats_map[k]["top1_mean"] for _, k, _ in p2]
    s2 = [stats_map[k]["top1_sd"] for _, k, _ in p2]
    b2 = ax.bar(range(len(p2)), m2, yerr=s2, capsize=3, color=[c for _, _, c in p2], edgecolor="#1f2937", width=0.58)
    ax.set_xticks(range(len(p2)))
    ax.set_xticklabels([n for n, _, _ in p2], fontsize=8.5)
    ax.set_ylim(53, 65.5)
    ax.set_title("Step 2：可学习时间注意力池化", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v, sd in zip(b2, m2, s2):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.20, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel C: Step 3 Five-Cue Boost
    p3 = [
        ("原单向GRU\n+五要素", "s7_motion_stdgru_e8", "#c4b5fd"),
        ("BiGRU+Attn\n无身体区域", "s7_full_noregion", "#a78bfa"),
        ("+E8(0.1)\n强对称区域", "s7_full_e8", "#fb7185"),
        ("+E6 固定\n身体区域", "s7_full_e6", "#f43f5e"),
        ("+E7 可学习\n身体区域", "s7_full_e7", "#dc2626"),
    ]
    ax = axes[2]
    m3 = [stats_map[k]["top1_mean"] for _, k, _ in p3]
    s3 = [stats_map[k]["top1_sd"] for _, k, _ in p3]
    b3 = ax.bar(range(len(p3)), m3, yerr=s3, capsize=3, color=[c for _, _, c in p3], edgecolor="#1f2937", width=0.58)
    ax.set_xticks(range(len(p3)))
    ax.set_xticklabels([n for n, _, _ in p3], fontsize=8.5)
    ax.set_ylim(55, 76)
    ax.set_title("Step 3：手语五要素 + 双向注意力", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, v, sd in zip(b3, m3, s3):
        ax.text(bar.get_x() + bar.get_width() / 2, v + sd + 0.25, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out_dir / "three_steps_ablation.png")
    plt.close(fig)


def main():
    out_dir = ROOT / "outputs/team_runs/final_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked_csv_dir = ROOT / "experiments/results/route2"
    tracked_csv_dir.mkdir(parents=True, exist_ok=True)
    tracked_fig_dir = ROOT / "docs/figures"
    tracked_fig_dir.mkdir(parents=True, exist_ok=True)

    runs, per_class, per_signer, new_run_rows = load_all_runs()
    all_keys = [
        "e6_full", "e7_full", "e8_full",
        "shape_zero30", "boundary_const30", "e7_neutral_fill", "e7_full_flag",
        "e6_height", "e7_height", "e7_height_winpool", "e8_height", "e8_sym001_height",
        "e6_attn", "e7_attn", "e8_sym001_attn", "e8_attn",
        "s7_motion_stdgru_e8", "s7_full_noregion", "s7_full_e6", "s7_full_e7", "s7_full_e8",
    ]
    stats_list, stats_map = [], {}
    for k in all_keys:
        st = condition_stats(runs, k)
        if st is not None:
            stats_list.append(st)
            stats_map[k] = st

    pairs = [
        ("boundary_const30", "shape_zero30"),
        ("e6_height", "boundary_const30"),
        ("e7_height", "boundary_const30"),
        ("e7_height", "e7_neutral_fill"),
        ("e7_height", "e7_full_flag"),
        ("e8_sym001_height", "e8_height"),
        ("e8_sym001_height", "e6_height"),
        ("e8_attn", "e8_full"),
        ("e8_attn", "e7_height"),
        ("e8_attn", "e7_attn"),
        ("e8_attn", "e6_attn"),
        ("s7_motion_stdgru_e8", "e8_full"),
        ("s7_full_e6", "s7_full_noregion"),
        ("s7_full_e7", "s7_full_noregion"),
        ("s7_full_e8", "s7_full_noregion"),
        ("s7_full_e7", "s7_full_e6"),
        ("s7_full_e7", "e7_height"),
        ("s7_full_e7", "e7_full"),
    ]
    pair_rows = [paired_diff(runs, a, b) for a, b in pairs if a in stats_map and b in stats_map]

    with (out_dir / "all_conditions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats_list[0].keys()))
        w.writeheader()
        w.writerows(stats_list)
    with (out_dir / "key_contrasts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pair_rows[0].keys()))
        w.writeheader()
        w.writerows(pair_rows)

    # Save per-signer improvement table
    signer_rows = []
    if "s7_full_e7" in per_signer and "e8_attn" in per_signer:
        for sid in sorted(per_signer["s7_full_e7"]):
            signer_rows.append(dict(
                signer_id=sid,
                boundary_const30=per_signer.get("boundary_const30", {}).get(sid, ""),
                e8_sym001_height=per_signer.get("e8_sym001_height", {}).get(sid, ""),
                e8_attn=per_signer["e8_attn"].get(sid, ""),
                s7_full_noregion=per_signer["s7_full_noregion"].get(sid, ""),
                s7_full_e6=per_signer["s7_full_e6"].get(sid, ""),
                s7_full_e7=per_signer["s7_full_e7"].get(sid, ""),
                s7_full_e8=per_signer["s7_full_e8"].get(sid, ""),
            ))
        with (out_dir / "per_signer_progression.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(signer_rows[0].keys()))
            w.writeheader()
            w.writerows(signer_rows)

    (out_dir / "final_summary.json").write_text(
        json.dumps(dict(conditions=stats_list, contrasts=pair_rows, per_signer=signer_rows), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    make_figures(stats_map, out_dir)

    # Sync aggregated tables and figures to tracked directories (no weights, images, or landmarks)
    with (tracked_csv_dir / "runs_180.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(new_run_rows[0].keys()))
        w.writeheader()
        w.writerows(new_run_rows)
    for csv_name in ("all_conditions.csv", "key_contrasts.csv", "per_signer_progression.csv"):
        shutil.copy2(out_dir / csv_name, tracked_csv_dir / csv_name)
    for fig_name in ("route2_progression.png", "three_steps_ablation.png"):
        shutil.copy2(out_dir / fig_name, tracked_fig_dir / fig_name)

    print("Saved consolidated summary and figures to", out_dir)
    for r in stats_list:
        print(f"  {r['condition']:22s} | Top-1: {r['top1_mean']:6.2f}% ± {r['top1_sd']:4.2f}% "
              f"| Top-5: {r['top5_mean']:6.2f}% | max_fold={r['max_fold_top1']:6.2f}% | attn={r['stroke_attn_pct']}")
    print("\nPaired Contrasts (12 seed x fold pairs):")
    for p in pair_rows:
        print(f"  {p['pair']:34s} | {p['diff_pp']:+6.2f} pp ± {p['sd_pp']:5.2f} "
              f"[s0={p['seed0_pp']:+.2f}, s1={p['seed1_pp']:+.2f}, s2={p['seed2_pp']:+.2f}] ({p['pos_tie_neg']})")
    if signer_rows:
        print("\nPer-Signer Progression (% Top-1):")
        for sr in signer_rows:
            print(" ", sr)


if __name__ == "__main__":
    main()

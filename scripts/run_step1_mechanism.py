"""Run and summarize Step 1 temporal boundary and symmetry experiments on V2 4-fold CV."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.temporal_inputs import Study, read_config, output_path, read_json, sha, write_json
from src.features.fast_region_cache import FastRegionCache
from src.models.step1_mechanism import (
    STEP1_CONDITIONS,
    base_method_for,
    configure_step1_model,
    forward_step1,
    has_trainable_geometry,
)
from src.training.baseline import build_formal_optimizer
from src.training.sanity import metrics

DEFAULT_CONFIG = ROOT / "configs/step1_mechanism_v2.yaml"
STUDY_CACHE = {}


class FastStudyWrapper:
    """Wraps Study with contiguous in-RAM tensors and precomputed static region geometry."""

    def __init__(self, study_root: Path):
        self.study = Study(study_root)
        self.meta = self.study.meta
        self.time_mask = self.study.raw["time_mask"].clone().contiguous()
        self.lengths = self.time_mask.sum(dim=1)
        self.target = self.study.raw["target"].clone().contiguous()
        self.shape = self.study.shape.clone().contiguous()
        self.fixed = self.study.fixed.clone().contiguous()
        self.keep = self.study.windows["height"].clone().contiguous()
        ref_model, _, _ = self.study.model("e7", 0, 1)
        self.fast_cache = FastRegionCache(self.study.raw, ref_model.encoder)

    def split(self, fold: int, role: str) -> np.ndarray:
        return self.study.split(fold, role)

    def model(self, method: str, seed: int, fold: int):
        return self.study.model(method, seed, fold)

    def fast_batch(self, ids: np.ndarray) -> dict:
        idx = torch.as_tensor(ids, dtype=torch.long)
        end = int(self.lengths[idx].max())
        return dict(
            batch_ids=idx,
            batch_end=end,
            fast_cache=self.fast_cache,
            time_mask=self.time_mask[idx, :end],
            target=self.target[idx],
            shape=self.shape[idx, :end],
            fixed=self.fixed[idx, :end],
            keep=self.keep[idx, :end],
        )


def job_name(condition: str, seed: int, fold: int) -> str:
    return f"{condition}_s{seed}_f{fold}"


@torch.no_grad()
def evaluate_condition(model, study: FastStudyWrapper, ids: np.ndarray, condition: str, bs: int):
    model.eval()
    scores = []
    for i in range(0, len(ids), bs):
        b = study.fast_batch(ids[i:i + bs])
        scores.append(forward_step1(model, b, condition))
    y = study.target[torch.as_tensor(ids, dtype=torch.long)]
    z = torch.cat(scores)
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite validation logits")
    ce = float(F.cross_entropy(z, y))
    acc = float((z.argmax(1) == y).double().mean())
    return ce, acc, z.numpy()


def build_optimizer(model, cfg: dict, condition: str):
    if has_trainable_geometry(condition):
        return build_formal_optimizer(model, cfg)
    t = cfg["training"]
    return torch.optim.AdamW(
        model.backbone.parameters(),
        lr=t["learning_rate"],
        weight_decay=t["weight_decay"],
    )


def fit_one(study: FastStudyWrapper, model, cfg: dict, job: tuple, folder: Path, epochs: int, smoke: bool):
    condition, seed, fold = job
    t = cfg["training"]
    train_ids = study.split(fold, "train")
    val_ids = study.split(fold, "val")
    if smoke:
        train_ids, val_ids = train_ids[:12], val_ids[:12]

    # Verify strict signer disjointness and exclusion of holdout signers 06/07
    train_signers = {study.meta["ids"][i].split("/")[0] for i in train_ids}
    val_signers = {study.meta["ids"][i].split("/")[0] for i in val_ids}
    if train_signers & val_signers or (train_signers | val_signers) & {"Participant_06", "Participant_07"}:
        raise ValueError("Signer leakage detected")

    opt = build_optimizer(model, cfg, condition)
    rng = np.random.default_rng(seed)
    bs = t["batch_size"]
    use_geom = has_trainable_geometry(condition)
    params_to_clip = list(model.parameters()) if use_geom else list(model.backbone.parameters())

    init_ce = evaluate_condition(model, study, train_ids, condition, bs)[0]
    history = []
    for epoch in range(1, epochs + 1):
        order = train_ids[rng.permutation(len(train_ids))]
        model.train()
        total_loss, correct, max_norm = 0.0, 0, 0.0
        for start in range(0, len(order), bs):
            b = study.fast_batch(order[start:start + bs])
            opt.zero_grad(set_to_none=True)
            z = forward_step1(model, b, condition)
            loss = F.cross_entropy(z, b["target"])
            if use_geom:
                prior, symmetry = model.encoder.regularizers()
                loss = loss + prior + symmetry
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                params_to_clip, t["gradient_clip_norm"], error_if_nonfinite=True
            )
            max_norm = max(max_norm, float(norm))
            opt.step()
            total_loss += float(loss.detach()) * len(z)
            correct += int((z.detach().argmax(1) == b["target"]).sum())
        val_ce, val_acc, scores = evaluate_condition(model, study, val_ids, condition, bs)
        history.append(dict(
            epoch=epoch,
            train_objective=total_loss / len(train_ids),
            train_top1=correct / len(train_ids),
            validation_ce=val_ce,
            validation_top1=val_acc,
            max_gradient=max_norm,
        ))

    torch.save(
        dict(job=job, epoch=epochs, model=model.state_dict()),
        folder / f"epoch{epochs}.pt",
    )
    final_ce, final_train_acc, _ = evaluate_condition(model, study, train_ids, condition, bs)
    if smoke and not final_ce < init_ce:
        raise ValueError(f"Smoke test loss did not decrease: {init_ce} -> {final_ce}")
    write_json(
        folder / "training.json",
        dict(job=job, initial_ce=init_ce, final_ce=final_ce, final_train_top1=final_train_acc, history=history),
    )
    return scores


def run_job(study_root: Path, out_root: Path, plan: dict, job: tuple, mode: str) -> str:
    t0 = time.perf_counter()
    if study_root not in STUDY_CACHE:
        STUDY_CACHE[study_root] = FastStudyWrapper(study_root)
    study = STUDY_CACHE[study_root]
    condition, seed, fold = job
    smoke = mode == "smoke"
    folder = out_root / ("sanity" if smoke else job_name(*job))
    result_path = folder / "result.json"
    if result_path.exists() and not smoke:
        return f"existing {folder.name}"

    base_m = base_method_for(condition)
    model, cfg, entry = study.model(base_m, seed, fold)
    model = configure_step1_model(model, cfg, len(study.meta["classes"]), condition)
    bs = cfg["training"]["batch_size"]
    epochs = plan["sanity_steps"] if smoke else plan["epoch"]

    if folder.exists():
        for f in folder.iterdir():
            f.unlink()
    else:
        folder.mkdir(parents=True, exist_ok=False)

    saved_scores = fit_one(study, model, cfg, job, folder, epochs, smoke)

    # Reload checkpoint into a fresh model instance and verify exact match
    fresh_model, fresh_cfg, _ = study.model(base_m, seed, fold)
    fresh_model = configure_step1_model(fresh_model, fresh_cfg, len(study.meta["classes"]), condition)
    ckpt = torch.load(folder / f"epoch{epochs}.pt", map_location="cpu", weights_only=True)
    fresh_model.load_state_dict(ckpt["model"])

    val_ids = study.split(fold, "val")
    if smoke:
        val_ids = val_ids[:12]
    ce, acc, reloaded_scores = evaluate_condition(fresh_model, study, val_ids, condition, bs)
    np.testing.assert_allclose(reloaded_scores, saved_scores, rtol=0, atol=0)

    sample_ids = [study.meta["ids"][i] for i in val_ids]
    rep = metrics(
        reloaded_scores,
        study.target[torch.as_tensor(val_ids, dtype=torch.long)].numpy(),
        dict(signer_id=[v.split("/")[0] for v in sample_ids]),
        study.meta["classes"],
        study.meta["labels"],
    )
    elapsed = time.perf_counter() - t0
    # Record learned symmetry gap if learnable
    sym_l2 = None
    if has_trainable_geometry(condition):
        with torch.no_grad():
            theta = fresh_model.encoder.bounded(fresh_model.encoder.paired_raw)
            sym_l2 = float(torch.linalg.vector_norm(theta[:, 0] - theta[:, 1], dim=-1).mean())
    rep.update(
        scope="Development only",
        job=list(job),
        condition=condition,
        ce=ce,
        seconds=elapsed,
        epoch=epochs,
        mean_paired_asymmetry_l2=sym_l2,
        source_config=entry["config"],
    )
    np.save(folder / "scores.npy", reloaded_scores)
    write_json(result_path, rep)
    return f"{folder.name} top1={rep['top1']*100:.2f}% top5={rep['top5']*100:.2f}% ({elapsed:.1f}s)"


def summarize(study_root: Path, out_root: Path, plan: dict):
    study = Study(study_root)
    seeds, folds = plan["seeds"], plan["folds"]

    # Load existing baseline runs from temporal_regions_study_v2 for paired comparisons
    prior_runs = {}
    with (study_root / "summary/runs.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cname = row["method"]
            prior_runs[(cname, int(row["seed"]), int(row["fold"]))] = (
                float(row["top1"]),
                float(row["top5"]),
            )

    new_runs = {}
    sym_gaps = {}
    for cond in plan["conditions"]:
        gaps = []
        for s, f in product(seeds, folds):
            res = read_json(out_root / job_name(cond, s, f) / "result.json")
            new_runs[(cond, s, f)] = (float(res["top1"]), float(res["top5"]))
            if res.get("mean_paired_asymmetry_l2") is not None:
                gaps.append(res["mean_paired_asymmetry_l2"])
        if gaps:
            sym_gaps[cond] = float(np.mean(gaps))

    all_runs = {**prior_runs, **new_runs}
    display_order = [
        "shape_zero30",
        "boundary_const30",
        "e6_full",
        "e6_height",
        "e7_full",
        "e7_center",
        "e7_stop",
        "e7_neutral_fill",
        "e7_full_flag",
        "e7_height",
        "e7_height_winpool",
        "e8_full",
        "e8_height",
        "e8_sym001_height",
    ]

    summary_rows = []
    for cond in display_order:
        if (cond, seeds[0], folds[0]) not in all_runs:
            continue
        seed_top1, seed_top5 = [], []
        for s in seeds:
            seed_top1.append(np.mean([all_runs[(cond, s, f)][0] for f in folds]))
            seed_top5.append(np.mean([all_runs[(cond, s, f)][1] for f in folds]))
        summary_rows.append(dict(
            condition=cond,
            top1_mean_pct=round(float(np.mean(seed_top1)) * 100, 4),
            top1_seed_sd_pct=round(float(np.std(seed_top1, ddof=1)) * 100, 4),
            top5_mean_pct=round(float(np.mean(seed_top5)) * 100, 4),
            top5_seed_sd_pct=round(float(np.std(seed_top5, ddof=1)) * 100, 4),
            mean_paired_asymmetry=round(sym_gaps[cond], 5) if cond in sym_gaps else "",
        ))

    contrasts_spec = [
        ("boundary_const30", "shape_zero30", "纯时间边界提示的独立收益（无身体区域）"),
        ("e6_height", "boundary_const30", "窗内固定身体语义区域相对纯时间提示的净贡献"),
        ("e7_height", "boundary_const30", "窗内可学习语义区域相对纯时间提示的净贡献"),
        ("e7_height", "e7_neutral_fill", "窗外置零 vs 窗外填恒定纯中性向量"),
        ("e7_neutral_fill", "e7_full", "仅把窗外真实输出替换为恒定纯中性向量"),
        ("e7_full_flag", "e7_full", "保留全程位置并拼接 1 维窗口边界标记"),
        ("e7_height", "e7_full_flag", "窗外位置置零 vs 全程位置加边界标记"),
        ("e8_sym001_height", "e8_height", "抬手窗口下弱软对称(0.01) vs 原强软对称(0.1)"),
        ("e8_sym001_height", "e6_height", "抬手窗口下弱软对称 E8 vs 固定区域 E6"),
        ("e7_height_winpool", "e7_height", "仅在抬手窗口帧池化 vs 全序列平均池化"),
        ("e7_height_winpool", "e7_full", "抬手窗口位置+窗口池化 vs 原始全程 E7"),
    ]
    contrast_rows = []
    for a, b_name, desc in contrasts_spec:
        diffs = [
            (all_runs[(a, s, f)][0] - all_runs[(b_name, s, f)][0]) * 100
            for s, f in product(seeds, folds)
        ]
        seed_diffs = [
            np.mean([(all_runs[(a, s, f)][0] - all_runs[(b_name, s, f)][0]) * 100 for f in folds])
            for s in seeds
        ]
        pos = sum(1 for d in diffs if d > 1e-12)
        tie = sum(1 for d in diffs if abs(d) <= 1e-12)
        neg = sum(1 for d in diffs if d < -1e-12)
        contrast_rows.append(dict(
            contrast=f"{a} - {b_name}",
            diff_pp=round(float(np.mean(diffs)), 4),
            pair_sd_pp=round(float(np.std(diffs, ddof=1)), 4),
            seed0_pp=round(float(seed_diffs[0]), 4),
            seed1_pp=round(float(seed_diffs[1]), 4),
            seed2_pp=round(float(seed_diffs[2]), 4),
            pos_tie_neg=f"{pos}/{tie}/{neg}",
            meaning=desc,
        ))

    summary_dir = out_root / "summary"
    summary_dir.mkdir(exist_ok=True)
    with (summary_dir / "accuracy.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (summary_dir / "contrasts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(contrast_rows[0].keys()))
        w.writeheader()
        w.writerows(contrast_rows)
    write_json(summary_dir / "summary.json", dict(accuracy=summary_rows, contrasts=contrast_rows))

    print("\n=== Step 1 Accuracy Summary (V2 200-word, 8-signer 4-fold x 3 seeds) ===")
    for r in summary_rows:
        print(f"  {r['condition']:20s} | Top-1: {r['top1_mean_pct']:6.2f}% ± {r['top1_seed_sd_pct']:4.2f}% "
              f"| Top-5: {r['top5_mean_pct']:6.2f}% | asym={r['mean_paired_asymmetry']}")
    print("\n=== Step 1 Key Paired Contrasts ===")
    for r in contrast_rows:
        print(f"  {r['contrast']:36s} | {r['diff_pp']:+6.2f} pp (pos/tie/neg={r['pos_tie_neg']}) | {r['meaning']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=["smoke", "train", "summarize"], required=True)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()

    plan = read_config(args.config)
    study_root = ROOT / plan["temporal_study"]
    out_root = output_path(plan["output"])
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        for cond in ("boundary_const30", "e7_neutral_fill", "e7_full_flag", "e7_height_winpool"):
            msg = run_job(study_root, out_root, plan, (cond, 0, 1), "smoke")
            print("SMOKE OK:", cond, "->", msg, flush=True)
        return

    if args.mode == "summarize":
        return summarize(study_root, out_root, plan)

    if not (out_root / "sanity/result.json").exists():
        raise ValueError("Run --mode smoke first")

    work_items = [
        (cond, s, f)
        for s, f in product(plan["seeds"], plan["folds"])
        for cond in plan["conditions"]
    ]
    workers = args.workers or plan["workers"]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_job, study_root, out_root, plan, j, "train") for j in work_items]
        for idx, fut in enumerate(as_completed(futures), 1):
            print(f"[{idx:02d}/{len(work_items)}] {fut.result()}", flush=True)
    print(f"Step 1 wall time: {time.perf_counter() - t0:.1f}s", flush=True)
    summarize(study_root, out_root, plan)


if __name__ == "__main__":
    main()

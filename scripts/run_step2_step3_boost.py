"""Unified fast trainer and evaluator for Step 2 (Temporal Attention) and Step 3 (Stage 7 Boost).

Strictly runs on the 8 development signers (4-fold CV x 3 seeds, 200 words), leaving frozen M6
files and holdout signers (06, 07) completely untouched.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import product
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.temporal_inputs import Study, output_path, read_config, read_json, write_json
from src.features.fast_region_cache import FastRegionCache
from src.features.gruber_regions import GruberRegionEncoder
from src.features.learnable_regions import LearnableRegionEncoder
from src.features.motion_and_interpolation import build_non_region_motion_features
from src.features.representations import position_representation
from src.models.temporal_attention_gru import AttentionSequenceGRU
from src.training.sanity import metrics

WORKER_ENV = {}


class EnrichedStudyEnv:
    """Per-worker in-RAM cache for baseline_198 and enriched_motion features + FastRegionCache."""

    def __init__(self, study_root: Path, need_enriched: bool, positions=None):
        self.study = Study(study_root)
        self.meta = self.study.meta
        self.classes = self.meta["classes"]
        self.labels = self.meta["labels"]

        self.time_mask = self.study.raw["time_mask"].clone().contiguous()
        self.lengths = self.time_mask.sum(dim=1)
        self.target = self.study.raw["target"].clone().contiguous()
        self.keep = self.study.windows["height"].clone().contiguous()

        # Baseline (non-interpolated) tensors for Step 2 exact parity
        self.base_shape = self.study.shape.clone().contiguous()  # [1600, T, 168]
        self.base_e6 = self.study.fixed.clone().contiguous()  # [1600, T, 30]
        ref_enc = GruberRegionEncoder(smooth=True, softness=0.1, epsilon=1e-8, palm_epsilon=1e-4)
        self.base_region_cache = FastRegionCache(self.study.raw, ref_enc)

        # Interpolated + motion/orientation/bilateral tensors for Step 3
        self.enriched_non_region = None
        self.interp_e6 = None
        self.interp_region_cache = None
        if need_enriched:
            non_reg, interp_raw = build_non_region_motion_features(
                self.study.raw, palm_epsilon=1e-4, shoulder_epsilon=1e-4, use_interpolation=True, max_gap=3
            )
            self.enriched_non_region = non_reg  # [1600, T, 328]
            if positions:
                self.position_inputs = {}
                for key, mode in (("e3", "e3_body"), ("e4_g4", "e4_grid")):
                    rep = position_representation(positions[key])
                    values = rep.transform(interp_raw)
                    torch.testing.assert_close(values[..., :168], non_reg[..., :168])
                    pos = values[..., 168:]
                    width = positions[key].get("pad_to", pos.size(-1))
                    if width < pos.size(-1):
                        raise ValueError("Cannot discard position channels")
                    self.position_inputs[mode] = F.pad(pos, (0, width-pos.size(-1))).contiguous()
            self.interp_region_cache = FastRegionCache(interp_raw, ref_enc)
            with torch.no_grad():
                all_ids = torch.arange(len(self.time_mask))
                self.interp_e6 = self.interp_region_cache.region_vectors(
                    ref_enc, all_ids, self.time_mask.shape[1]
                ).flatten(2).contiguous()

        self.splits = {
            (f, r): self.study.split(f, r)
            for f in (1, 2, 3, 4)
            for r in ("train", "val")
        }
        # Release study handle after copying needed arrays to minimize per-worker RAM
        del self.study

    def split(self, fold: int, role: str) -> np.ndarray:
        return self.splits[(fold, role)]


class CombinedModel(nn.Module):
    def __init__(self, encoder: LearnableRegionEncoder | None, backbone: AttentionSequenceGRU):
        super().__init__()
        self.encoder = encoder
        self.backbone = backbone


def set_deterministic_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def build_condition_model(spec: dict, num_classes: int, seed: int) -> CombinedModel:
    set_deterministic_seed(seed)
    feat_mode = spec["features"]
    reg_mode = spec["region"]

    base_dim = 168 if feat_mode == "baseline_198" else 328
    reg_dim = spec.get("position_dim", 0 if reg_mode == "none" else 30)
    in_dim = base_dim + reg_dim

    encoder = None
    if reg_mode in ("e7_learn", "e8_learn"):
        encoder = LearnableRegionEncoder(
            softness=0.1,
            epsilon=1e-8,
            palm_epsilon=1e-4,
            offset_limit_h=0.75,
            axis_scale_limit=2.0,
            lambda_prior=0.01,
            lambda_sym=float(spec.get("lambda_sym", 0.0)),
        )

    # Re-seed backbone identically to baseline SequenceGRU when encoder created zero tensors
    torch.manual_seed(seed)
    backbone = AttentionSequenceGRU(
        input_size=in_dim,
        num_classes=num_classes,
        hidden_size=int(spec["hidden_size"]),
        num_layers=int(spec["num_layers"]),
        bidirectional=bool(spec["bidirectional"]),
        dropout=float(spec["dropout"]),
        bottleneck=32,
        input_proj_dim=spec.get("input_proj_dim"),
        pooling=spec["pooling"],
    )
    return CombinedModel(encoder, backbone)


def assemble_input(env: EnrichedStudyEnv, model: CombinedModel, spec: dict, ids: np.ndarray):
    idx = torch.as_tensor(ids, dtype=torch.long)
    end = int(env.lengths[idx].max())
    tmask = env.time_mask[idx, :end]
    target = env.target[idx]
    keep = env.keep[idx, :end]

    if spec["features"] == "baseline_198":
        non_reg = env.base_shape[idx, :end]
        rcache = env.base_region_cache
        fixed_reg = env.base_e6[idx, :end]
    else:
        non_reg = env.enriched_non_region[idx, :end]
        rcache = env.interp_region_cache
        fixed_reg = env.interp_e6[idx, :end]

    reg_mode = spec["region"]
    if reg_mode == "none":
        x = non_reg
    elif reg_mode in ("e3_body", "e4_grid"):
        x = torch.cat((non_reg, env.position_inputs[reg_mode][idx, :end]), dim=-1)
    elif reg_mode == "e6_fixed":
        x = torch.cat((non_reg, fixed_reg), dim=-1)
    elif reg_mode in ("e7_learn", "e8_learn"):
        reg = rcache.region_vectors(model.encoder, idx, end).flatten(2)
        x = torch.cat((non_reg, reg), dim=-1)
    else:
        raise ValueError(f"Unknown region mode: {reg_mode}")
    return x, tmask, target, keep


@torch.no_grad()
def evaluate_model(env: EnrichedStudyEnv, model: CombinedModel, spec: dict, ids: np.ndarray, bs: int):
    model.eval()
    scores_list = []
    stroke_mass_list = []
    stroke_len_ratio_list = []
    for i in range(0, len(ids), bs):
        part = ids[i:i + bs]
        x, tmask, _, keep = assemble_input(env, model, spec, part)
        logits, alpha = model.backbone.forward_with_attention(x, tmask)
        scores_list.append(logits)
        stroke_mass_list.append((alpha * keep.to(alpha.dtype)).sum(dim=1))
        stroke_len_ratio_list.append(keep.sum(dim=1).float() / tmask.sum(dim=1).float())

    y = env.target[torch.as_tensor(ids, dtype=torch.long)]
    z = torch.cat(scores_list)
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite evaluation scores")
    ce = float(F.cross_entropy(z, y))
    acc = float((z.argmax(1) == y).double().mean())
    stroke_mass = float(torch.cat(stroke_mass_list).mean())
    stroke_ratio = float(torch.cat(stroke_len_ratio_list).mean())
    return ce, acc, z.numpy(), stroke_mass, stroke_ratio


def job_key(cond: str, seed: int, fold: int) -> str:
    return f"{cond}_s{seed}_f{fold}"


def run_single(config_path: Path, job: tuple, mode: str, *, shared=None, destination=None) -> str:
    t0 = time.perf_counter()
    plan = read_config(config_path)
    study_root = ROOT / plan["temporal_study"]
    need_enriched = any(c["features"] == "enriched_motion" for c in plan["conditions"].values())
    if shared is None:
        cache_id = (str(config_path), str(study_root), need_enriched)
        if cache_id not in WORKER_ENV:
            WORKER_ENV[cache_id] = EnrichedStudyEnv(study_root, need_enriched, plan.get("positions"))
        shared = WORKER_ENV[cache_id]
    env = shared

    cond, seed, fold = job
    spec = plan["conditions"][cond]
    smoke = mode == "smoke"
    out_root = output_path(plan["output"])
    folder = destination or out_root / ("sanity" if smoke else job_key(cond, seed, fold))
    result_path = folder / "result.json"
    if result_path.exists() and not smoke:
        return f"existing {folder.name}"

    if destination is not None:
        folder.mkdir(parents=True, exist_ok=False)
    elif folder.exists():
        for f in folder.iterdir():
            f.unlink()
    else:
        folder.mkdir(parents=True, exist_ok=False)

    train_ids = env.split(fold, "train")
    val_ids = env.split(fold, "val")
    if smoke:
        train_ids, val_ids = train_ids[:12], val_ids[:12]

    train_signers = {env.meta["ids"][i].split("/")[0] for i in train_ids}
    val_signers = {env.meta["ids"][i].split("/")[0] for i in val_ids}
    if train_signers & val_signers or (train_signers | val_signers) & {"Participant_06", "Participant_07"}:
        raise ValueError("Signer leakage detected")

    model = build_condition_model(spec, len(env.classes), seed)
    if model.encoder is not None:
        params = [
            {"params": model.backbone.parameters(), "weight_decay": 0.01},
            {"params": model.encoder.parameters(), "weight_decay": 0.0},
        ]
    else:
        params = [{"params": model.backbone.parameters(), "weight_decay": 0.01}]
    opt = torch.optim.AdamW(params, lr=0.003, weight_decay=0.01)

    epochs = int(plan["sanity_steps"] if smoke else plan["epoch"])
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        if spec.get("cosine_lr", False)
        else None
    )
    bs = int(plan["batch_size"])
    ls = float(spec.get("label_smoothing", 0.0))
    rng = np.random.default_rng(seed)

    init_ce = evaluate_model(env, model, spec, train_ids, bs)[0]
    history = []
    for ep in range(1, epochs + 1):
        order = train_ids[rng.permutation(len(train_ids))]
        model.train()
        tot_loss, correct, max_gn = 0.0, 0, 0.0
        for start in range(0, len(order), bs):
            part = order[start:start + bs]
            x, tmask, y, _ = assemble_input(env, model, spec, part)
            opt.zero_grad(set_to_none=True)
            logits = model.backbone(x, tmask)
            loss = F.cross_entropy(logits, y, label_smoothing=ls)
            if model.encoder is not None:
                p_reg, s_reg = model.encoder.regularizers()
                loss = loss + p_reg + s_reg
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            max_gn = max(max_gn, float(gn))
            opt.step()
            tot_loss += float(loss.detach()) * len(logits)
            correct += int((logits.detach().argmax(1) == y).sum())
        if scheduler is not None:
            scheduler.step()
        if destination is not None and (ep == 1 or ep % 5 == 0):
            with (folder / "epochs.csv").open("a",encoding="utf8") as stream:
                print(ep, tot_loss/len(order), correct/len(order), max_gn,
                      time.perf_counter()-t0, sep=",", file=stream)
        if ep == 1 or ep % 10 == 0 or ep == epochs:
            v_ce, v_acc, v_scores, s_mass, s_ratio = evaluate_model(env, model, spec, val_ids, bs)
            history.append(dict(
                epoch=ep,
                train_loss=tot_loss / len(train_ids),
                train_top1=correct / len(train_ids),
                val_ce=v_ce,
                val_top1=v_acc,
                stroke_attn_mass=s_mass,
                max_grad=max_gn,
            ))

    ckpt_path = folder / f"epoch{epochs}.pt"
    torch.save(dict(job=list(job), epoch=epochs, model=model.state_dict()), ckpt_path)
    final_ce = evaluate_model(env, model, spec, train_ids, bs)[0]
    if smoke and not final_ce < init_ce:
        raise ValueError(f"Smoke loss did not drop: {init_ce} -> {final_ce}")

    # Independent reload verification
    fresh = build_condition_model(spec, len(env.classes), seed)
    fresh.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True)["model"])
    r_ce, r_acc, r_scores, r_mass, r_ratio = evaluate_model(env, fresh, spec, val_ids, bs)
    np.testing.assert_allclose(r_scores, v_scores, rtol=0, atol=0)

    sample_ids = [env.meta["ids"][i] for i in val_ids]
    rep = metrics(
        r_scores,
        env.target[torch.as_tensor(val_ids, dtype=torch.long)].numpy(),
        dict(signer_id=[sid.split("/")[0] for sid in sample_ids]),
        env.classes,
        env.labels,
    )
    sym_l2 = None
    if fresh.encoder is not None:
        with torch.no_grad():
            th = fresh.encoder.bounded(fresh.encoder.paired_raw)
            sym_l2 = float(torch.linalg.vector_norm(th[:, 0] - th[:, 1], dim=-1).mean())

    elapsed = time.perf_counter() - t0
    rep.update(
        scope="Development only",
        parameters=sum(p.numel() for p in model.parameters()),
        validation_ids=sample_ids,
        train_signers=sorted(train_signers),
        validation_signers=sorted(val_signers),
        job=list(job),
        condition=cond,
        ce=r_ce,
        seconds=elapsed,
        epoch=epochs,
        stroke_attention_mass=r_mass,
        stroke_length_ratio=r_ratio,
        mean_paired_asymmetry_l2=sym_l2,
    )
    np.save(folder / "scores.npy", r_scores)
    write_json(folder / "training.json", dict(job=list(job), initial_ce=init_ce, final_ce=final_ce, history=history))
    write_json(result_path, rep)
    return (f"{folder.name} top1={rep['top1']*100:.2f}% top5={rep['top5']*100:.2f}% "
            f"stroke_attn={r_mass*100:.1f}% ({elapsed:.1f}s)")


def summarize_stage(config_path: Path):
    plan = read_config(config_path)
    study_root = ROOT / plan["temporal_study"]
    out_root = output_path(plan["output"])
    seeds, folds = plan["seeds"], plan["folds"]

    prior = {}
    with (study_root / "summary/runs.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            prior[(r["method"], int(r["seed"]), int(r["fold"]))] = (
                float(r["top1"]), float(r["top5"])
            )

    runs = dict(prior)
    attn_mass = {}
    asym = {}
    for cond in plan["conditions"]:
        masses, gaps = [], []
        for s, f in product(seeds, folds):
            res = read_json(out_root / job_key(cond, s, f) / "result.json")
            runs[(cond, s, f)] = (float(res["top1"]), float(res["top5"]))
            masses.append(res["stroke_attention_mass"])
            if res.get("mean_paired_asymmetry_l2") is not None:
                gaps.append(res["mean_paired_asymmetry_l2"])
        attn_mass[cond] = float(np.mean(masses))
        if gaps:
            asym[cond] = float(np.mean(gaps))

    refs = ["e6_full", "e6_height", "e7_full", "e7_height", "e8_full", "e8_height"]
    ordered = refs + list(plan["conditions"].keys())
    rows = []
    for cond in ordered:
        if (cond, seeds[0], folds[0]) not in runs:
            continue
        s_t1 = [np.mean([runs[(cond, s, f)][0] for f in folds]) for s in seeds]
        s_t5 = [np.mean([runs[(cond, s, f)][1] for f in folds]) for s in seeds]
        rows.append(dict(
            condition=cond,
            top1_mean_pct=round(float(np.mean(s_t1)) * 100, 4),
            top1_seed_sd_pct=round(float(np.std(s_t1, ddof=1)) * 100, 4),
            top5_mean_pct=round(float(np.mean(s_t5)) * 100, 4),
            top5_seed_sd_pct=round(float(np.std(s_t5, ddof=1)) * 100, 4),
            stroke_attn_mass_pct=round(attn_mass[cond] * 100, 2) if cond in attn_mass else "",
            mean_paired_asymmetry=round(asym[cond], 5) if cond in asym else "",
        ))

    summary_dir = out_root / "summary"
    summary_dir.mkdir(exist_ok=True)
    with (summary_dir / "accuracy.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    write_json(summary_dir / "summary.json", dict(stage=plan["stage_name"], accuracy=rows))

    print(f"\n=== {plan['stage_name']} Summary (V2 200-word, 8-signer 4-fold x 3 seeds) ===")
    for r in rows:
        extra = f" | stroke_attn={r['stroke_attn_mass_pct']}%" if r["stroke_attn_mass_pct"] != "" else ""
        print(f"  {r['condition']:22s} | Top-1: {r['top1_mean_pct']:6.2f}% ± {r['top1_seed_sd_pct']:4.2f}% "
              f"| Top-5: {r['top5_mean_pct']:6.2f}%{extra}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["smoke", "train", "summarize"], required=True)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()

    plan = read_config(args.config)
    out_root = output_path(plan["output"])
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mode == "smoke":
        for cond in plan["conditions"]:
            msg = run_single(args.config, (cond, 0, 1), "smoke")
            print("SMOKE OK:", cond, "->", msg, flush=True)
        return

    if args.mode == "summarize":
        return summarize_stage(args.config)

    if not (out_root / "sanity/result.json").exists():
        raise ValueError("Run --mode smoke first")

    jobs = [
        (cond, s, f)
        for s, f in product(plan["seeds"], plan["folds"])
        for cond in plan["conditions"]
    ]
    workers = args.workers or int(plan["workers"])
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_single, args.config, j, "train") for j in jobs]
        for idx, fut in enumerate(as_completed(futs), 1):
            print(f"[{idx:02d}/{len(jobs)}] {fut.result()}", flush=True)
    print(f"{plan['stage_name']} wall time: {time.perf_counter() - t0:.1f}s", flush=True)
    summarize_stage(args.config)


if __name__ == "__main__":
    main()

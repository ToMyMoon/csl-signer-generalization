"""Word contrasts, cross-signer distances and frozen-backbone interventions."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.extract_region_diagnostics import CONFIG, EXCHANGES, PAIRED, read_json
from src.features.gruber_regions import REGIONS
from src.training.baseline import output_path, read_config
from src.training.sanity import sha, write_json


def pool(x, valid, lengths, bins):
    """Return global and time-bin means, excluding unobserved frames."""
    seq = np.repeat(np.arange(len(lengths)), lengths)
    index = np.arange(len(seq)) - np.repeat(np.cumsum(lengths)-lengths, lengths)
    group = seq*bins + index*bins//lengths[seq]
    totals = np.zeros((len(lengths)*bins, x.shape[1]), dtype=np.float64)
    np.add.at(totals, group[valid], x[valid])
    totals = totals.reshape(len(lengths), bins, -1)
    counts = np.bincount(group[valid], minlength=len(lengths)*bins).reshape(-1, bins, 1)
    whole = totals.sum(1) / np.maximum(1, counts.sum(1))
    whole[counts.sum(1)[:, 0] == 0] = np.nan
    parts = np.where(counts > 0, totals/np.maximum(1, counts), whole[:, None])
    return whole, parts


def frames(arrays, split, seeds):
    def get(m, seed=0):
        return arrays[f"{split}_x_{m}_{seed}"]
    shape = get("e1")
    features = {"e1": shape[:, :126].reshape(-1, 2, 63)}
    valid = shape[:, 126:].reshape(-1, 2, 21).all(2)
    for m in ("e2", "e3", "e4_g4"):
        x = get(m)
        valid &= x[:, -2:].astype(bool)
        features[m] = x[:, :-2].reshape(len(x), 2, -1)
    for m in ("e5", "e6", "e7", "e8"):
        for s in (seeds if m in ("e7", "e8") else [0]):
            x = get(m, s).reshape(-1, 2, len(REGIONS))
            valid &= x.sum(2) > 0
            features[f"{m}_{s}" if m in ("e7", "e8") else m] = x
    return features, valid


def descriptors(arrays, split, features, mask, hand, bins, words):
    order = arrays[split+"_order"]
    out = {}
    for m, x in features.items():
        whole, parts = pool(x[:, hand], mask[:, hand], arrays[split+"_lengths"], bins)
        out[m] = (whole[order].reshape(-1, words, whole.shape[-1]),
                  parts[order].reshape(-1, words, bins*whole.shape[-1]))
    return out


def distances(a, b):
    return torch.cdist(torch.from_numpy(a), torch.from_numpy(b),
                       compute_mode="donot_use_mm_for_euclid_dist").numpy()


def median_dist(x, minimum):
    d = distances(x, x)
    support = np.isfinite(d).sum(0)
    good = support >= minimum
    np.fill_diagonal(good, False)
    result = np.full(good.shape, np.inf)
    result[good] = np.nanmedian(d[:, good], axis=0)
    return result


def select_pairs(train, plan):
    centers, path = train["e3"]
    motion = path - np.tile(centers, plan["bins"])
    shape = median_dist(train["e1"][1], plan["min_people"])
    move = median_dist(motion, plan["min_people"])
    loc = median_dist(centers, plan["min_people"])
    def normalize(x):
        scale = np.median(x[np.isfinite(x)])
        if not scale > 0:
            raise ValueError("Degenerate word distances")
        return x/scale
    cost = normalize(shape) + normalize(move)
    k, n = plan["neighbors"], plan["per_group"]
    if k < 2*n or n < 1:
        raise ValueError("Overlapping pair groups")
    rows = []
    for i, row in enumerate(cost):
        if np.isfinite(row).sum() < k:
            continue
        neighbors = np.argsort(row, kind="stable")[:k]
        ordered = neighbors[np.argsort(loc[i, neighbors], kind="stable")]
        for group, other in (("near", ordered[:n]), ("far", ordered[-n:])):
            for j in other:
                rows.append((i, j, group, shape[i,j], move[i,j], loc[i,j]))
    return rows


def rank_stats(d):
    # Rows are queries, columns are words from the same reference person.
    correct = np.diagonal(d, axis1=-2, axis2=-1)
    keep = np.isfinite(correct)
    valid = np.isfinite(d) & ~np.eye(d.shape[-1], dtype=bool)
    count = valid.sum(-1)
    keep &= count > 0
    d, valid, count, correct = d[keep], valid[keep], count[keep], correct[keep, None]
    if not len(d):
        raise ValueError("No complete cross-person comparisons")
    other = np.where(valid, d, 0).sum(1)/count
    wins = ((d > correct) & valid).sum(1)
    ties = ((d == correct) & valid).sum(1)
    return dict(n=len(d), within=correct.mean(), between=other.mean(),
                ratio=correct.mean()/other.mean(), rank=((wins+.5*ties)/count).mean(),
                match=((wins+ties == count)/(ties+1)).mean())


def compare_locations(train, val, cols, tables):
    for name, (mean, parts) in train.items():
        if name == "e1":
            continue
        m, seed = (name.split("_") if name.startswith(("e7_", "e8_")) else (name, "fixed"))
        for i, (x, y) in enumerate(zip((mean, parts), val[name])):
            for split, query in (("train", x), ("val", y)):
                a, b = np.indices((len(query), len(x))).reshape(2, -1)
                if split == "train":
                    a, b = a[a != b], b[a != b]
                result = rank_stats(distances(query[a], x[b]))
                tables["distances"].append(dict(**cols, method=m, seed=seed, split=split,
                                                pool=["mean", "thirds"][i], **result))


def channel_changes(x, valid, plan, cols, tables):
    base = x["e6"][valid]
    for m in ("e7", "e8"):
        for seed in plan["seeds"]:
            y = x[f"{m}_{seed}"][valid]
            delta = np.abs(y-base)
            key = dict(**cols, method=m, seed=seed)
            tables["changes"].append(dict(**key, hands=len(y), l1=delta.sum(1).mean(),
                                     switched=(base.argmax(1) != y.argmax(1)).mean()))
            for j, region in enumerate(REGIONS):
                tables["channels"].append(dict(**key, region=region, fixed=base[:,j].mean(),
                                               learned=y[:,j].mean(), abs_delta=delta[:,j].mean()))


def accuracy(score):
    target = np.arange(len(score)) % score.shape[1]
    correct = score.argmax(1) == target
    best = np.argpartition(-score, 4, axis=1)[:, :5]
    loss = torch.nn.functional.cross_entropy(torch.from_numpy(score).double(), torch.from_numpy(target).long())
    return dict(top1=correct.mean(), top5=(best == target[:, None]).any(1).mean(), ce=loss.item())


def evaluate(arrays, meta, pairs, plan, fold, tables, matrices):
    words, labels = meta["classes"], meta["gloss"]
    idx = np.arange(len(words))
    for i, j, group, shape, move, loc in pairs:
        tables["candidates"].append(dict(fold=fold, word=words[i], gloss=labels[i], other=words[j],
                                         alternative=labels[j], group=group, shape=shape, motion=move, location=loc))
    for seed in plan["seeds"]:
        for split, people in meta["people"].items():
            for net in (plan["methods"] if split == "val" else EXCHANGES):
                native = arrays[f"{split}_y_{net}_{net}_{seed}"]
                for enc in (net, *EXCHANGES.get(net, ())):
                    score = arrays[f"{split}_y_{net}_{enc}_{seed}"]
                    cols = dict(fold=fold, seed=seed, split=split, net=net, encoder=enc)
                    pred, original = score.argmax(1), native.argmax(1)
                    truth = np.tile(idx, len(people))
                    tables["interventions"].append(dict(**cols, **accuracy(score),
                        changed=(pred != original).mean(),
                        fixed=((pred == truth) & (original != truth)).mean(),
                        lost=((pred != truth) & (original == truth)).mean()))
                    if split != "val":
                        continue
                    name = net+"_"+enc
                    if name not in matrices:
                        matrices[name] = np.zeros((len(words), len(words)), int)
                    np.add.at(matrices[name], (truth, pred), 1)
                    per_person = score.reshape(len(people), len(words), -1)
                    for p, z in zip(people, per_person):
                        tables["signers"].append(dict(**cols, signer=p, **accuracy(z)))
                    for group in ("near", "far"):
                        a, b = np.array([(i,j) for i,j,g,*_ in pairs if g == group]).T
                        margin = per_person[:,a,a]-per_person[:,a,b]
                        tables["contrasts"].append(dict(**cols, group=group, n=margin.size,
                            win=((margin > 0)+.5*(margin == 0)).mean(),
                            direct_error=(pred.reshape(len(people), -1)[:,a] == b).mean()))
                    if enc == net and net != "e6":
                        base = arrays[f"val_y_e6_e6_{seed}"].argmax(1)
                        tables["flips"].append(dict(**cols, changed=(base != pred).mean(),
                            fixed=((pred == truth) & (base != truth)).mean(),
                            lost=((pred != truth) & (base == truth)).mean()))


def geometry_stats(parameters, tables):
    for m, runs in parameters.items():
        names = list(runs[0][0])
        theta = np.array([[[r[name] for name in names] for r in fold] for fold in runs])
        for j, name in enumerate(names):
            x = theta[:, :, j]
            tables["geometry"].append(dict(method=m, region=name, dx=x[...,0].mean(),
                dy=x[...,1].mean(), shift=np.linalg.norm(x[...,:2],axis=-1).mean(),
                width=np.exp(x[...,2]).mean(), height=np.exp(x[...,3]).mean(),
                fold_sd=np.linalg.norm(x.mean(1).std(0, ddof=1)[:2]),
                seed_sd=np.linalg.norm(x.std(1,ddof=1)[:,:2], axis=1).mean()))
        paired = [theta[:,:,names.index(r+"_left")]-theta[:,:,names.index(r+"_right")] for r in PAIRED]
        flat = theta[:,:,:-2].reshape(*theta.shape[:2], -1)
        flat = np.concatenate((flat, theta[:,:,-2:,2]), axis=2)
        unit = flat / np.maximum(np.linalg.norm(flat, axis=2, keepdims=True), 1e-12)
        def cosine(x):
            i,j = np.triu_indices(x.shape[1], 1)
            return (x[:,i]*x[:,j]).sum(-1).mean()
        tables["stability"].append(dict(method=m, symmetry=np.linalg.norm(paired, axis=-1).mean(),
            cosine_same_fold=cosine(unit), cosine_same_seed=cosine(unit.transpose(1,0,2)),
            shift=np.linalg.norm(theta[:,:,:-2,:2],axis=-1).mean(),
            scale_change=np.abs(np.exp(theta[:,:,:-2,2:])-1).mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--input")
    parser.add_argument("--name", default="analysis")
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    plan = read_config(args.config)
    root = output_path(args.input or plan["output"])
    if read_json(root/"extraction.json")["config"] != sha(args.config):
        raise ValueError("Use matching extraction config")
    out = output_path(root/args.name)
    tables, matrices, parameters = defaultdict(list), {}, defaultdict(list)
    for fold in plan["folds"]:
        meta = read_json(root/f"fold{fold}.json")
        with np.load(root/f"fold{fold}.npz", allow_pickle=False) as archive:
            arrays = dict(archive)
        words = len(meta["classes"])
        summary = {}
        for split in ("train", "val"):
            x, valid = frames(arrays, split, plan["seeds"])
            if split == "train":
                hand = int(valid.sum(0).argmax())
            summary[split] = descriptors(arrays, split, x, valid, hand, plan["bins"], words)
            channel_changes(x, valid, plan, dict(fold=fold, split=split), tables)
            tables["coverage"].append(dict(fold=fold, split=split, hand=hand, frames=len(valid),
                valid_frames=valid[:,hand].sum(), sequences=len(arrays[split+"_lengths"]),
                valid_sequences=np.isfinite(summary[split]["e3"][0][...,0]).sum()))
        pairs = select_pairs(summary["train"], plan)
        evaluate(arrays, meta, pairs, plan, fold, tables, matrices)
        compare_locations(summary["train"], summary["val"], dict(fold=fold), tables)
        for m in ("e7", "e8"):
            parameters[m].append([meta["params"][f"{m}_{s}"] for s in plan["seeds"]])
        print(f"fold {fold}: {len(pairs)} directional comparisons", flush=True)
    geometry_stats(parameters, tables)
    for i, word in enumerate(meta["classes"]):
        row = dict(word=word, gloss=meta["gloss"][i])
        for name, matrix in matrices.items():
            if matrix[i].sum() != 2*len(plan["folds"])*len(plan["seeds"]):
                raise ValueError("Missing predictions")
            row[name] = matrix[i,i]/matrix[i].sum()
        tables["words"].append(row)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/"confusion.npz", **matrices)
    for name, rows in tables.items():
        with (out/(name+".csv")).open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(out/"analysis.json", dict(seconds=time.perf_counter()-start, script=sha(__file__),
        input_sha256={p.name:sha(p) for p in root.glob("fold*.*")}, rows={k:len(v) for k,v in tables.items()}))


if __name__ == "__main__":
    main()

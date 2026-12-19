"""Analyze V2 training coverage and render comparable training-only geometry figures."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plot_learnable_regions import frame_geometry, model_for, photo_overlay, schematic
from scripts.run_final_evaluation import fit_status, read_json, representations
from scripts.run_learnable_region_experiments import checkpoint_geometry, geometry_summary
from scripts.summarize_baseline import describe
from src.features.gruber_regions import REGIONS
from src.features.representations import representation_for
from src.training.baseline import ProtocolData, output_path, tensors, write_csv
from src.training.final_protocol import load_freeze, relative
from src.training.sanity import sha, write_json


def read_development(frozen, out):
    index, = frozen["v1_development_index"]
    v1 = read_json(ROOT/index)
    v2 = read_json(out/"v2_development_index.json")
    if set(v1) != set(v2) or set(v2) != set(frozen["runs"]):
        raise ValueError("Both vocabularies need all frozen developmental results")
    for ident, record in v1.items():
        if sha(ROOT/record["last_metrics"]) != record["last_metrics_sha256"]:
            raise ValueError(f"V1 results changed: {ident}")
    for ident, entry in frozen["runs"].items():
        if fit_status(entry) != v2[ident]:
            raise ValueError(f"V2 run and index disagree: {ident}")
    return {"V1":v1, "V2":v2}


def training_coverage(data, model, train, selection):
    counts = {c:np.zeros(len(REGIONS), dtype=np.int64) for c in data.classes}
    frames = 0
    with torch.inference_mode():
        for start in range(0, len(train), 32):
            subset = train[start:start+32]
            batch = tensors(subset)
            vectors, geom = model.region_vectors(batch, details=True)
            active = ((vectors > 0) & geom["hand_ok"][..., None]).any(dim=-2)
            active &= batch["time_mask"][..., None]
            frames += int(batch["time_mask"].sum())
            for sample, row in zip(subset, active.sum(dim=1).numpy()):
                counts[sample["class_id"]] += row
    per_class = {c:dict(zip(REGIONS, map(int, v))) for c, v in counts.items()}
    regions = {}
    for i, name in enumerate(REGIONS):
        ranked = sorted(counts, key=lambda c:(-counts[c][i], c))
        total = sum(int(row[i]) for row in counts.values())
        regions[name] = dict(active_frames=total, fraction=total/frames,
                             top_classes=[dict(class_id=c, gloss=data.labels[c], frames=int(counts[c][i]))
                                          for c in ranked[:5] if counts[c][i]])
    return dict(scope="V2 fixed training only", training=selection, frames=frames, regions=regions,
                per_class=per_class, definition="Count real frames with at least one observed hand active in E5.")


def geometry_figures(figures, data, train, fixed, v2):
    figures.mkdir()
    references = read_json(ROOT/"outputs/m4_regions_20261203/training_region_coverage.json")["overlays"]
    samples = {s["sample_id"]:s for s in train}
    models = {m:[model_for(r) for r in v2 if r["method"] == m and r["fold"] is not None]
              for m in ("e7", "e8")}
    sources = []
    for ref in (v for v in references if v["region"] in ("eyes", "chest")):
        sample = samples[ref["sequence"]]
        if sample["signer_id"] not in data.protocol["roles"]["train"]:
            raise ValueError("Only fixed-training images may be rendered")
        j = int(np.flatnonzero(sample["source_rows"] == ref["source_row"]).item())
        batch = tensors([sample])
        initial = frame_geometry(fixed, batch, j)
        learned = {m:[frame_geometry(encoder, batch, j) for encoder in group]
                   for m, group in models.items()}
        source = ROOT/data.features.records[ref["source_row"]]["path"]
        with Image.open(source) as im:
            img = np.asarray(im.convert("RGB"))
        overlay = figures/f"training_{ref['region']}.png"
        photo_overlay(overlay, img, sample, j, initial, learned)
        paths = [overlay]
        if ref["region"] == "chest":
            for method, geometries in learned.items():
                path = figures/f"{method}_drift.png"
                schematic(path, f"{method.upper()} V2", sample, j, initial, geometries)
                paths.append(path)
        sources.extend(dict(file=relative(p), signer=sample["signer_id"], row=ref["source_row"]) for p in paths)
    write_json(figures/"sources.json", sources)
    return sources


def analyze(frozen, out):
    development = read_development(frozen, out)
    config = representations()
    hard = config["e5"]
    hard["dataset"]["vocabulary"] = "V2"
    data = ProtocolData(hard)
    torch.set_num_threads(hard["training"]["num_threads"])
    train, info = data.samples(None, "train")
    if set(info["signers"]) != set(data.protocol["roles"]["train"]):
        raise ValueError("Coverage requires fixed training")
    coverage = training_coverage(data, representation_for(hard["representation"]).transform, train, info)
    write_json(out/"training_region_coverage.json", coverage)
    write_csv(out/"training_region_coverage.csv", ["region", "active_frames", "fraction"],
              ([name, entry["active_frames"], entry["fraction"]] for name, entry in coverage["regions"].items()))
    geometry_rows, geometry = [], {}
    for vocab, rows in development.items():
        geometry[vocab] = {}
        for method in ("e7", "e8"):
            runs = [dict(r, geometry=checkpoint_geometry(r, config[method])) for r in rows.values()
                    if r["method"] == method and r["fold"] is not None]
            if len(runs) != 12:
                raise ValueError("Geometry comparison requires 12 checkpoints per method")
            stats = geometry_summary(runs, config[method])
            offsets = [float(np.linalg.norm(v[:2])) for r in runs
                       for sides in r["geometry"]["actual"].values() for v in sides.values() if len(v) == 4]
            stats.update(offset_norm_h=describe(offsets), max_offset_norm_h=max(offsets))
            geometry[vocab][method] = stats
            for region, sides in stats["regions"].items():
                for side, properties in sides.items():
                    for parameter, values in properties.items():
                        geometry_rows.append([vocab, method, region, side, parameter, values["n"],
                                              values["mean"], values["sd"], values.get("near_boundary", ""),
                                              values.get("maximum_fraction", "")])
    write_csv(out/"geometry_drift.csv", ["vocabulary", "method", "region", "side", "parameter",
                                        "n", "mean", "sd", "near_boundary", "maximum_fraction"], geometry_rows)
    fixed = representation_for(config["e6"]["representation"]).transform
    sources = geometry_figures(out/"geometry_figures", data, train, fixed, development["V2"].values())
    write_json(out/"development_analysis.json", dict(geometry=geometry, figures=sources,
                                                    coverage=relative(out/"training_region_coverage.json")))
    print("V2 fixed-training coverage and V1/V2 geometry comparison saved", flush=True)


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

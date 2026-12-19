"""Measure the effect of removing one E6 region at a time on fixed V2 validation."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_final_evaluation import SEEDS, fit_status, read_json, run_key
from scripts.summarize_baseline import describe
from src.features.gruber_regions import REGIONS
from src.training.baseline import ProtocolData, batches, build_model, read_config, setup
from src.training.final_protocol import load_freeze
from src.training.sanity import write_json


@torch.inference_mode()
def one_seed(entry, data):
    row = fit_status(entry)
    config = read_config(ROOT/entry["config"])
    setup(config)
    model, _ = build_model(config, data.classes)
    state = torch.load(ROOT/row["checkpoint"], weights_only=True, map_location="cpu")
    model.load_state_dict(state["model_state"])
    model.eval()
    samples, selection = data.samples(None, "val")
    if selection != state["data"]["val"] or set(selection["signers"]) != set(data.protocol["roles"]["val"]):
        raise ValueError("Only use the fixed validation participants")
    correct = {name:0 for name in ("intact", *REGIONS)}
    for batch in batches(samples, config["training"]["batch_size"]):
        features = model.encoder(batch)
        for key in correct:
            masked = features.clone()
            if key != "intact":
                # The encoder appends two consecutive region vectors after the hand shape.
                channels = masked[..., -2*len(REGIONS):].unflatten(-1, (2, len(REGIONS)))
                channels[..., REGIONS.index(key)] = 0
            logits = model.backbone(masked, batch["time_mask"])
            correct[key] += int((logits.argmax(-1) == batch["target"]).sum())
    baseline = correct["intact"]/len(samples)
    if baseline != read_json(ROOT/row["last_metrics"])["top1"]:
        raise ValueError("Intact E6 does not reproduce fixed validation performance")
    return dict(seed=entry["seed"], selection=selection, intact_top1=baseline,
                drop={k:(correct["intact"]-correct[k])/len(samples) for k in REGIONS})


def main():
    frozen = load_freeze()
    out = ROOT/frozen["output_dir"]
    entries = [frozen["runs"][run_key("e6", seed, None)] for seed in SEEDS]
    data = ProtocolData(read_config(ROOT/entries[0]["config"]))
    rows = [one_seed(entry, data) for entry in entries]
    summary = {name:describe([r["drop"][name] for r in rows]) for name in REGIONS}
    write_json(out/"e6_validation_ablation.json", dict(seeds=rows, drop=summary))
    print("Verified intact E6 for all seeds and evaluated", len(summary), "region masks on fixed V2 val")


if __name__ == "__main__":
    main()

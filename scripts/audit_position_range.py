"""Measure grid coverage on V1 fixed-training sequences only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features.representations import body_centers, hand_shape, image_centers
from src.training.baseline import ProtocolData, batches, output_path, read_config
from src.training.sanity import sha, write_json


FROZEN_BACKBONE_SHA = "9a98d4e77c11e497a562bfe3079e3733c210894c5a13faf9fc5eda04f11b27d6"
FROZEN_BACKBONE = ROOT / "configs/backbone_v1.yaml"
POSITION_CONFIG = ROOT / "configs/position_representations_v1.yaml"
PERCENTILES = [0, 1, 5, 25, 50, 75, 95, 99, 100]


def read_frozen_backbone():
    if sha(FROZEN_BACKBONE) != FROZEN_BACKBONE_SHA:
        raise ValueError("The P02 backbone file changed")
    return read_config(FROZEN_BACKBONE)


def audit(data, config, batch_size):
    samples, split = data.samples(None, "train")
    if data.version != "V1" or set(split["signers"]) != set(data.protocol["roles"]["train"]):
        raise ValueError("The grid audit requires only the six fixed V1 training signers")
    grid = config["grid"]
    ranges = [grid["x_range"], grid["y_range"]]
    lo, hi = np.array(ranges).T
    coordinates = []
    for batch in batches(samples, batch_size):
        _, valid = hand_shape(batch, config["palm_epsilon"])
        centers, present = image_centers(batch, valid)
        relative, mask = body_centers(batch, centers, present, config["shoulder_epsilon"])
        coordinates.append(relative[mask].numpy())
    points = np.concatenate(coordinates)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("No valid body-relative points or nonfinite coordinates")
    below, above = points < lo, points > hi
    outside = int((below | above).any(axis=1).sum())
    fraction = outside / len(points)
    quantiles = np.percentile(points, PERCENTILES, axis=0)
    return dict(vocabulary=data.version, scope="fixed_train_only", split=split,
                frames=sum(s["original_length"] for s in samples), grid=grid,
                valid_hand_positions=len(points), outside_points=outside, outside_fraction=fraction,
                axis_below_count=dict(zip(("x", "y"), map(int, below.sum(axis=0)))),
                axis_above_count=dict(zip(("x", "y"), map(int, above.sum(axis=0)))),
                quantiles={str(p): dict(x=float(x), y=float(y)) for p, (x, y) in zip(PERCENTILES, quantiles)},
                passed=fraction <= grid["max_training_outside_fraction"],
                backbone_sha256=FROZEN_BACKBONE_SHA, representation_config_sha256=sha(POSITION_CONFIG),
                data_sha256=data.hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    frozen = read_frozen_backbone()
    torch.set_num_threads(frozen["training"]["num_threads"])
    data = ProtocolData(frozen)
    result = audit(data, read_config(POSITION_CONFIG), frozen["training"]["batch_size"])
    out = output_path(args.output_dir)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "training_position_distribution.json", result)
    print(json.dumps({k: result[k] for k in ("valid_hand_positions", "outside_points", "outside_fraction",
                                            "axis_below_count", "axis_above_count", "quantiles", "passed")}))
    if not result["passed"]:
        raise SystemExit("STOP: E3 exceeds the training-only grid coverage limit")


if __name__ == "__main__":
    main()

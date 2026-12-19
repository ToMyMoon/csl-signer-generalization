"""Read P04's separate full-frame face bundle and align sparse anchors by source row."""
import json
from pathlib import Path

import numpy as np

from src.features.gruber_regions import FACE_ANCHORS
from src.training.sanity import ROOT, sha


class FaceAnchors:
    def __init__(self, config, data):
        root = (ROOT / config["face_bundle"]).resolve()
        if not root.is_relative_to(ROOT / "data/processed"):
            raise ValueError("Face metadata must stay below data/processed")
        index = config["face_mapping"]
        if set(index) != set(FACE_ANCHORS):
            raise ValueError("The face mapping must define each documented anchor")
        metadata = root/"metadata.json"
        arrays = root/"face_xy.npz"
        info = json.loads(metadata.read_text(encoding="utf-8"))
        records = (Path(data.protocol["feature_dir"])/"records.json").as_posix()
        hashes = {p.relative_to(ROOT).as_posix():sha(p) for p in (metadata,arrays)}
        if (info["records_sha256"] != data.hashes[records] or info["frames"] != len(data.features.records)
                or info["array_sha256"] != hashes[arrays.relative_to(ROOT).as_posix()] or info["points"] != 478):
            raise ValueError("Face features are inconsistent with the frozen source rows")
        with np.load(arrays,allow_pickle=False) as payload:
            xy, mask = payload["xy"], payload["usable"]
        face_shape = (info["frames"],478)
        if xy.shape != (*face_shape,2) or xy.dtype != np.float32 or mask.shape != face_shape or mask.dtype != np.bool_:
            raise ValueError("Unexpected face feature shape or dtype")
        if not np.isfinite(xy).all() or np.any((xy<0)|(xy>1)) or np.any(xy[~mask]):
            raise ValueError("Unexpected face coordinate or mask value")
        self.xyz = np.zeros((len(mask),len(FACE_ANCHORS),2),dtype=np.float32)
        self.mask = np.zeros(self.xyz.shape[:-1],dtype=bool)
        for j,name in enumerate(FACE_ANCHORS):
            source = index[name]
            if not source or not all(type(i) is int and 0<=i<478 for i in source):
                raise ValueError(f"Invalid mesh point for {name}")
            self.mask[:,j] = mask[:,source].all(axis=-1)
            self.xyz[:,j] = np.where(self.mask[:,j,None],xy[:,source].mean(axis=1),0.0)
        data.hashes.update(hashes)

    def add_to_sample(self, sample):
        rows, real = sample["source_rows"], sample["time_mask"]
        shape = (len(rows),len(FACE_ANCHORS))
        xy = np.zeros((*shape,2),dtype=np.float32)
        mask = np.zeros(shape,dtype=bool)
        xy[real],mask[real] = self.xyz[rows[real]], self.mask[rows[real]]
        return dict(sample,face_xy=xy,face_mask=mask)

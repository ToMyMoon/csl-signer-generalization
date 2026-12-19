"""Sequence inputs with separate point-validity and temporal-padding masks.

Source features remain image-relative and immutable. Zero filling is confined to
returned numeric inputs and always paired with a mask, never an interpolation.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from src.features.hand_assignment import validate_sequence


def temporal_indices(length, sample_count=None):
    """Endpoint-uniform, round-to-even indices; -1 means padding, never repetition."""
    if not isinstance(length, (int, np.integer)) or isinstance(length, bool) or length<1:
        raise ValueError("Sequence length must be a positive integer")
    if sample_count is None:
        return np.arange(length, dtype=np.int64)
    if not isinstance(sample_count, (int, np.integer)) or isinstance(sample_count, bool) or sample_count<1:
        raise ValueError("Sample count must be a positive integer or None")
    count = min(length, sample_count)
    if count==1:
        selected = [(length-1)//2]
    else:
        selected = [round(i*(length-1)/(count-1)) for i in range(count)]
    result = np.full(sample_count, -1, dtype=np.int64)
    result[:count] = selected
    return result


class LandmarkSequenceDataset:
    """Framework-independent sequence dataset; pose-defined hand sides are estimates."""
    def __init__(self, records, hand_xyz, hand_mask, pose_xyz, pose_mask,
                 side_to_detection, sample_count=None, view="front"):
        temporal_indices(1, sample_count)
        if not records:
            raise ValueError("Empty feature records")
        n = len(records)
        for value, shape, dtype in ((hand_xyz,(n,2,21,3),np.float32),
                                    (hand_mask,(n,2,21),np.bool_),
                                    (pose_xyz,(n,33,3),np.float32),
                                    (pose_mask,(n,33),np.bool_),
                                    (side_to_detection,(n,2),np.int64)):
            if value.shape!=shape or value.dtype!=dtype:
                raise ValueError("Feature shape or dtype mismatch")
        for xyz, mask in ((hand_xyz,hand_mask),(pose_xyz,pose_mask)):
            valid = np.isfinite(xyz).all(axis=-1) & (xyz[...,:2]>=0).all(axis=-1) & (xyz[...,:2]<=1).all(axis=-1)
            if (mask & ~valid).any():
                raise ValueError("Usable points must be finite and inside the source image")
        if not np.isin(side_to_detection,[-1,0,1]).all():
            raise ValueError("Invalid hand assignment")
        if ((side_to_detection[:,0]>=0)&(side_to_detection[:,0]==side_to_detection[:,1])).any():
            raise ValueError("A detection cannot occupy both sides")
        missing = side_to_detection<0
        if hand_mask[missing].any() or not np.isnan(hand_xyz[missing]).all():
            raise ValueError("Unassigned source hands must retain NaN/false")
        groups = defaultdict(list)
        self.records = []
        for i,r in enumerate(records):
            sequence = r["sequence"].replace("\\","/")
            parts = sequence.split("/")
            if r["row"]!=i or len(parts)!=3 or parts[1]!=view:
                raise ValueError("Row order or sequence view is invalid")
            if len(parts[2])!=4 or not parts[2].isascii() or not parts[2].isdigit():
                raise ValueError("Class IDs must preserve four digits")
            row = dict(r,sequence=sequence)
            groups[sequence].append(i)
            self.records.append(row)
        for indices in groups.values():
            validate_sequence([self.records[i] for i in indices])
        self.sequence_ids = sorted(groups)
        self.groups = dict(groups)
        self.class_to_index = {c:i for i,c in enumerate(sorted({s.split('/')[2] for s in groups}))}
        self.sample_count = sample_count
        self.hand_xyz, self.hand_mask = hand_xyz.copy(),hand_mask.copy()
        self.pose_xyz, self.pose_mask = pose_xyz.copy(),pose_mask.copy()
        self.side_to_detection = side_to_detection.copy()
        for array in (self.hand_xyz,self.hand_mask,self.pose_xyz,self.pose_mask,self.side_to_detection):
            array.flags.writeable = False

    @classmethod
    def from_directory(cls, directory, sample_count=None, expected_hashes=None):
        directory = Path(directory)
        for name, expected in (expected_hashes or {}).items():
            if name not in ("records.json","landmarks.npz","assigned_hands.npz"):
                raise ValueError("Unexpected feature artifact name")
            if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f"Feature checksum mismatch: {name}")
        records = json.loads((directory/"records.json").read_text(encoding="utf-8"))
        # Load compressed fields once, avoiding per-frame decompression.
        with np.load(directory/"landmarks.npz",allow_pickle=False) as raw:
            pose_xyz,pose_mask = raw["pose_xyz"][:,0],raw["pose_usable"][:,0]
        with np.load(directory/"assigned_hands.npz",allow_pickle=False) as aligned:
            return cls(records,aligned["xyz"],aligned["usable"],pose_xyz,pose_mask,
                       aligned["side_to_detection"],sample_count)

    def __len__(self):
        return len(self.sequence_ids)

    def __getitem__(self, index):
        sequence = self.sequence_ids[index]
        rows = np.asarray(self.groups[sequence],dtype=np.int64)
        selected = temporal_indices(len(rows),self.sample_count)
        time_mask = selected>=0
        source_rows = np.full(len(selected),-1,dtype=np.int64)
        source_rows[time_mask] = rows[selected[time_mask]]
        result = dict(sample_id=sequence,signer_id=sequence.split('/')[0],
                      class_id=sequence.split('/')[2],
                      target=np.int64(self.class_to_index[sequence.split('/')[2]]),
                      original_length=len(rows),source_indices=selected,
                      source_rows=source_rows,time_mask=time_mask)
        for prefix,xyz,mask in (("hand",self.hand_xyz,self.hand_mask),("pose",self.pose_xyz,self.pose_mask)):
            values = np.zeros((len(selected),*xyz.shape[1:]),dtype=np.float32)
            valid = np.zeros((len(selected),*mask.shape[1:]),dtype=bool)
            valid[time_mask] = mask[source_rows[time_mask]]
            values[time_mask] = np.where(valid[time_mask,...,None],xyz[source_rows[time_mask]],0)
            result[f"{prefix}_xyz"],result[f"{prefix}_mask"] = values,valid
        result["hand_valid"] = result["hand_mask"].any(axis=-1)
        sides = np.full((len(selected),2),-1,dtype=np.int64)
        sides[time_mask] = self.side_to_detection[source_rows[time_mask]]
        result["side_to_detection"] = sides
        return result


def collate_sequences(samples):
    """Pad a batch without confusing real zero-hand frames with padded time slots."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    width = max(len(s["time_mask"]) for s in samples)
    result = {key:[s[key] for s in samples] for key in ("sample_id","signer_id","class_id")}
    result["target"] = np.asarray([s["target"] for s in samples],dtype=np.int64)
    result["original_length"] = np.asarray([s["original_length"] for s in samples],dtype=np.int64)
    for key in ("hand_xyz","hand_mask","hand_valid","pose_xyz","pose_mask","time_mask",
                "source_indices","source_rows","side_to_detection"):
        first = samples[0][key]
        fill = -1 if key in ("source_indices","source_rows","side_to_detection") else 0
        value = np.full((len(samples),width,*first.shape[1:]),fill,dtype=first.dtype)
        for i,sample in enumerate(samples):
            value[i,:len(sample[key])] = sample[key]
        result[key] = value
    return result

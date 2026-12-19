"""Count activated hard regions and render four training-only alignment examples."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.audit_position_range import read_frozen_backbone
from src.features.gruber_regions import FACE_ANCHORS, RECTANGLES, REGIONS
from src.features.representations import representation_for
from src.training.baseline import ProtocolData, output_path, read_config, tensors
from src.training.sanity import write_json


REGION_CONFIG = ROOT / "configs/gruber_regions_v1.yaml"


def experiment_config(name):
    plan = read_config(REGION_CONFIG)
    config = read_frozen_backbone()
    config["stage"] = plan.pop("stage")
    config["representation"] = dict(name=name, **plan)
    return config


def overlay(path, source_image, geometry, anchors, face_mask, anchor_name):
    size = 768
    with Image.open(source_image) as source:
        original = source.convert("RGB").resize((size,size),Image.Resampling.BICUBIC)
    img = Image.new("RGB",(size+255,size+48),"#fafafa")
    img.paste(original,(0,0))
    draw = ImageDraw.Draw(img)
    palettes = ["#60efff","#93eafa","#00c5ff","#64e3ff","#6aeac2","#1dffb4",
                "#5abff5","#ffa953","#ffc066","#fed66a","#ffc950","#d598ff"]
    shared, half, centers, rects = [geometry[k] for k in ("shared","half","centers","rect_ok")]
    def point(xy):
        return (float(xy[0]*size),float(xy[1]*size))
    def box(center, extent, color):
        p,q = point(center-extent),point(center+extent)
        draw.rectangle((*p,*q),outline=color,width=2)
    for j,label in enumerate(RECTANGLES):
        color=palettes[j]
        y=80+27*j
        draw.rectangle((size+16,y+3,size+32,y+16),fill=color)
        draw.text((size+40,y),label,fill="#17283b")
        if not rects[:,j].any():
            continue
        if label=="other_hand":
            for side in range(2):
                if rects[side,j]:
                    box(centers[side,0,j],half[j],color)
        elif label in ("eyes","cheeks","ears","shoulders"):
            for side in range(2):
                box(shared[side,j],half[j],color)
        else:
            box(shared[0,j],half[j],color)
    for xy,show,name in zip(anchors,face_mask,FACE_ANCHORS):
        if show:
            x,y = point(xy)
            draw.ellipse((x-3,y-3,x+3,y+3), fill="white",outline="#232e3b",width=1)
            draw.text((x+4,y-10),name,fill="white",stroke_width=1,stroke_fill="#233344")
    for h,color in enumerate(("#ff45f5","#64ff52")):
        for p,label in enumerate(("C","I")):
            if not geometry["point_ok"][h,p]:
                continue
            x,y = point(geometry["points"][h,p])
            draw.ellipse((x-6,y-6,x+6,y+6),fill=color,outline="#122233",width=2)
            draw.text((x+8,y-5),label,fill=color,stroke_width=1,stroke_fill="#172134")
    draw.text((size+14,22),f"Fixed training example: {anchor_name}",fill="#17293d")
    draw.text((size+14,44),"Semantic regions and face anchors",fill="#283a4c")
    draw.text((14,size+14),"C = hand box center   I = index tip   Magenta = assigned L   Green = assigned R",
              fill="#1a2a39")
    with path.open("xb") as out:
        img.save(out,format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    config = experiment_config("e5_gruber_hard")
    data = ProtocolData(config)
    torch.set_num_threads(config["training"]["num_threads"])
    train, selection = data.samples(None,"train")
    if set(selection["signers"]) != set(data.protocol["roles"]["train"]):
        raise ValueError("The coverage audit and rendering require fixed training data only")
    model = representation_for(config["representation"]).transform
    geometry_by_class = {r:Counter() for r in REGIONS}
    target_regions = ("eyes","chest","neutral_space","other_hand")
    candidates = {r: [] for r in target_regions}
    occurrences = np.zeros(len(REGIONS),dtype=int)
    sampled = 0
    # Treat missing-hand neutral fill separately from observed neutral space.
    with torch.inference_mode():
        for start in range(0,len(train),32):
            selected = train[start:start+32]
            b = tensors(selected)
            vectors,g = model.region_vectors(b,details=True)
            active = ((vectors > 0) & g["hand_ok"][...,None]).any(dim=-2)
            occurrences += active.sum(dim=(0,1)).numpy()
            sampled += int(b["time_mask"].sum())
            for i,sample in enumerate(selected):
                result = active[i].sum(dim=0)
                for j,name in enumerate(REGIONS):
                    if result[j]:
                        geometry_by_class[name][sample["class_id"]] += int(result[j])
                score = vectors[i].amax(dim=-2)
                eligible = b["face_mask"][i].all(dim=-1)&g["hand_ok"][i].any(dim=-1)
                for name in target_regions:
                    # A neutral fill for an absent hand is not eligible for the neutral example.
                    values = vectors[i,...,REGIONS.index(name)]
                    values = torch.where(g["hand_ok"][i],values,0.0).amax(dim=-1)
                    values = torch.where(eligible,values,0.0)
                    v,j = values.max(dim=0)
                    if float(v) > 0:
                        candidates[name].append((float(v),sample["sample_id"],int(j),sample))
    target = output_path(args.output_dir)
    target.mkdir(parents=True, exist_ok=True)
    review = target/"training_overlays"
    review.mkdir(exist_ok=False)
    images, used = [], set()
    for region in target_regions:
        _,seq,j,sample = next(row for row in sorted(candidates[region],key=lambda r:(-r[0],r[1],r[2]))
                              if row[1] not in used)
        used.add(seq)
        if sample["signer_id"] not in data.protocol["roles"]["train"]:
            raise ValueError("Refusing to render an image outside fixed training")
        b = tensors([sample])
        g = model.geometry(b)
        source_row = int(sample["source_rows"][j])
        source = ROOT / data.features.records[source_row]["path"]
        path = review/f"{region}.png"
        overlay(path,source,{k:v[0,j].detach().numpy() for k,v in g.items()},
                sample["face_xy"][j],sample["face_mask"][j],region)
        images.append(dict(region=region,sequence=seq,source_row=source_row,path=path.relative_to(ROOT).as_posix()))
    stats = dict(scope="V1 fixed training only", training=selection, frames=sampled, overlays=images,
                 definition="At least one observed hand has a nonzero normalized E5 value; excludes missing-hand filler.",
                 regions={name:dict(active_frames=int(occurrences[j]), fraction=float(occurrences[j]/sampled),
                        top_classes=[dict(class_id=c,gloss=data.labels[c],frames=n) for c,n in geometry_by_class[name].most_common(5)])
                          for j,name in enumerate(REGIONS)})
    write_json(target/"training_region_coverage.json",stats)
    print(f"Checked {sampled} training frames and wrote {len(images)} alignment overlays.",flush=True)


if __name__ == "__main__":
    main()

"""Plot mean M5 rectangles and fold-to-fold movement on fixed training references."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_region_coverage import experiment_config
from scripts.run_learnable_region_experiments import make_config,read_json
from src.features.gruber_regions import RECTANGLES
from src.features.learnable_regions import PAIRED
from src.features.representations import representation_for
from src.training.baseline import ProtocolData, output_path, tensors
from src.training.sanity import write_json


COLORS=dict(zip(RECTANGLES,("#5065ad","#7449a9","#008ca6","#0068a8","#ab4573","#a23539",
                            "#d36624","#a68800","#517423","#168265","#646e39","#9b5b93")))
SKELETON=((0,11),(0,12),(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24))
FACE_SET=set(RECTANGLES[:8])


def model_for(run):
    config=make_config(run["method"])
    encoder=representation_for(config["representation"]).transform
    pt=torch.load(ROOT/run["output_dir"]/"last.pt",weights_only=True,map_location="cpu")["model_state"]
    encoder.load_state_dict({k.removeprefix("encoder."):v for k,v in pt.items() if k.startswith("encoder.")})
    return encoder


def frame_geometry(encoder,batch,j):
    with torch.inference_mode():
        g=encoder.geometry(batch)
    half=g["half"][0,j]
    sides=g["side_half"][0,j] if "side_half" in g else half.expand(2,-1,-1)
    shared=g["shared"][0,j]
    valid=g["rect_ok"][0,j]
    regions={}
    for i,name in enumerate(RECTANGLES):
        if name=="other_hand":
            centers=g["centers"][0,j,:,0,i]
            instances=[side for side in range(2) if valid[side,i]]
        else:
            centers=shared[:,i]
            instances=([0,1] if name in PAIRED else [0]) if valid[:,i].any() else []
        for side in instances:
            regions[name,side]=(centers[side].numpy(),sides[side,i].numpy())
    return regions


def draw_regions(ax,initial,learned,*,face_only=False, scatter=True):
    for name,side in initial:
        if face_only and name not in FACE_SET:
            continue
        color=COLORS[name]
        center,half=initial[name,side]
        ax.add_patch(Rectangle(center-half,*(2*half),fill=False,ls=(0,(4,3)),lw=1.25,ec=color,alpha=.65))
        centers=np.array([run[name,side][0] for run in learned])
        extent=np.mean([run[name,side][1] for run in learned],axis=0)
        mean=centers.mean(axis=0)
        ax.add_patch(Rectangle(mean-extent,*(2*extent),fill=False,ec=color,lw=1.9,alpha=.92))
        if scatter:
            ax.scatter(*centers.T,s=20,c=color,alpha=.65,zorder=5,linewidths=0)
            ax.scatter(*mean,s=38,marker="+",c=color,linewidths=1.4,zorder=6)


def legend(fig):
    styles=[Line2D([0],[0],color="#404b59",lw=1.3,ls="--",label="E6 initial"),
            Line2D([0],[0],color="#404b59",lw=2.0,label="learned mean"),
            Line2D([0],[0],color="#404b59",marker="o",ls="",markersize=4,label="one seed/fold center")]
    entries=[Line2D([0],[0],color=c,lw=2,label=r.replace("_"," ")) for r,c in COLORS.items()]
    fig.legend(handles=styles+entries,loc="lower center",bbox_to_anchor=(.5,.024),ncol=5,frameon=False,fontsize=9)


def reference_values(sample,j):
    xy=sample["pose_xyz"][j,:,:2]
    mask=sample["pose_mask"][j]
    center=(xy[11]+xy[12])*.5
    h=float(np.linalg.norm(center-xy[11]))
    if not (mask[[11,12]].all() and h>0):
        raise ValueError("Reference frame has no shoulder axis")
    return xy,mask,center,h


def h_units(regions,center,h):
    return {key:((xy-center)/h, half/h) for key,(xy,half) in regions.items()}


def schematic(path, title, sample,j,initial,learned):
    xy,mask,center,h=reference_values(sample,j)
    initial=h_units(initial,center,h)
    learned=[h_units(g,center,h) for g in learned]
    fig,axs=plt.subplots(1,2,figsize=(12,8),layout=None,width_ratios=(1.15,1))
    fig.subplots_adjust(left=.07,right=.97,bottom=.19,top=.88,wspace=.22)
    fig.suptitle(f"{title}  |  Region drift across 12 signer-fold runs",fontsize=18,x=.07,ha="left",weight="bold",y=.965)
    fig.text(.07,.916,"Reference: one fixed-training frame. Shoulder midpoint is (0, 0). H is half the shoulder span.",
             color="#3f5262",fontsize=10)
    skeleton=(xy-center)/h
    for detail,ax in enumerate(axs):
        for a,b in SKELETON:
            if mask[a] and mask[b]:
                ax.plot(*skeleton[[a,b]].T,color="#bbc7ce",lw=2,zorder=1)
        ax.scatter(*skeleton[[11,12]].T,c="#546c7b",s=22,zorder=2)
        draw_regions(ax,initial,learned,face_only=bool(detail))
        ax.set_title("Face detail" if detail else "Body reference",loc="left",fontsize=11)
        ax.set_aspect("equal")
        ax.set_xlabel("Horizontal position (H)")
        ax.set_ylabel("Vertical position (H), down is positive")
        bounded = [(xy, half) for group in [initial,*learned] for (label,_),(xy,half) in group.items()
                   if not detail or label in FACE_SET]
        lower = np.min([xy-half for xy,half in bounded],axis=0)
        upper = np.max([xy+half for xy,half in bounded],axis=0)
        if not detail:
            lower=np.minimum(lower,skeleton[mask].min(axis=0))
            upper=np.maximum(upper,skeleton[mask].max(axis=0))
        ax.set_xlim(lower[0]-.22,upper[0]+.22)
        # Preserve the full view at left; magnify the dense jaw/eye rectangles at right.
        ax.set_ylim(upper[1]+.22, max(lower[1]-.22,-2.25) if detail else lower[1]-.22)
        ax.grid(lw=.4,alpha=.25)
    legend(fig)
    fig.savefig(path,dpi=185,facecolor="white")
    plt.close(fig)


def photo_overlay(path,img,sample,j,initial,groups):
    xy,mask,origin,h=reference_values(sample,j)
    fig,axs=plt.subplots(1,2,figsize=(12,8),layout=None)
    fig.subplots_adjust(left=.06,right=.96,bottom=.19,top=.86,wspace=.20)
    fig.suptitle("Initial and learned rectangles on a training frame",fontsize=18,weight="bold",x=.06,ha="left",y=.97)
    fig.text(.06,.925,"Same photograph and reference H in both panels. Dashed: E6. Solid: mean of 12 runs.",
             color="#3f5262",fontsize=10)
    initial=h_units(initial,origin,h)
    xmin,xmax=(0-origin[0])/h,(1-origin[0])/h
    ymin,ymax=(0-origin[1])/h,(1-origin[1])/h
    for method,ax in zip(("e7","e8"),axs):
        ax.imshow(img,extent=(xmin,xmax,ymax,ymin),interpolation="nearest",alpha=.67)
        draw_regions(ax,initial,[h_units(g,origin,h) for g in groups[method]],scatter=False)
        ax.set_title(method.upper(),loc="left",fontsize=13)
        ax.set_xlim(xmin,xmax)
        ax.set_ylim(ymax,ymin)
        ax.set_xlabel("Horizontal position (H)")
        ax.set_ylabel("Vertical position (H)")
    legend(fig)
    fig.savefig(path,dpi=185,facecolor="white")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",required=True)
    parser.add_argument("--figure-dir",default="geometry_figures",choices=("geometry_figures","geometry_figures_final"))
    args=parser.parse_args()
    out=output_path(args.output_dir)
    figures=out/args.figure_dir
    if figures.exists():
        raise FileExistsError(figures)
    figures.mkdir(exist_ok=False)
    old=ROOT/"outputs/m4_regions_20261203/training_region_coverage.json"
    references=[v for v in read_json(old)["overlays"] if v["region"] in ("eyes","chest")]
    config=make_config("e7")
    torch.set_num_threads(config["training"]["num_threads"])
    data=ProtocolData(config)
    train,_=data.samples(None,"train")
    samples={s["sample_id"]:s for s in train}
    fixed=representation_for(experiment_config("e6_gruber_smooth")["representation"]).transform
    runs=[r for method in ("e7","e8") for r in read_json(out/f"{method}_runs.json")]
    groups={method:[model_for(r) for r in runs if r["method"]==method and r["fold"] is not None]
            for method in ("e7","e8")}
    if any(len(v)!=12 for v in groups.values()):
        raise ValueError("Expected 12 CV checkpoints per main method")
    paths=[]
    for ref in references:
        sample=samples[ref["sequence"]]
        if sample["signer_id"] not in data.protocol["roles"]["train"]:
            raise ValueError("Only fixed-training images may be rendered")
        j=int(np.flatnonzero(sample["source_rows"]==ref["source_row"]).item())
        batch=tensors([sample])
        initial=frame_geometry(fixed,batch,j)
        learned={method:[frame_geometry(encoder,batch,j) for encoder in models] for method,models in groups.items()}
        source=ROOT/data.features.records[ref["source_row"]]["path"]
        with Image.open(source) as im:
            img=np.asarray(im.convert("RGB"))
        overlay=figures/f"training_{ref['region']}.png"
        photo_overlay(overlay,img,sample,j,initial,learned)
        paths.append(dict(file=overlay.relative_to(ROOT).as_posix(),signer=sample["signer_id"],row=ref["source_row"]))
        if ref["region"]=="chest":
            for method,geometry in learned.items():
                path=figures/f"{method}_drift.png"
                schematic(path,method.upper(),sample,j,initial,geometry)
                paths.append(dict(file=path.relative_to(ROOT).as_posix(),signer=sample["signer_id"],row=ref["source_row"]))
    write_json(figures/"sources.json",paths)


if __name__=="__main__":
    main()

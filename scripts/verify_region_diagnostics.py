"""Audit the diagnostics against source predictions and render the comparison figure."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.extract_region_diagnostics import CONFIG, read_json, run_key
from src.training.baseline import read_config, output_path
from src.training.sanity import sha, write_json


def table(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(root, plan):
    out = root/"analysis"
    stress = root/"stress"
    for folder, name, script in [(root,"extraction","extract"),(out,"analysis","analyze"),
                                 (stress,"stress","stress")]:
        record = read_json(folder/(name+".json"))
        if sha(ROOT/f"scripts/{script}_region_diagnostics.py") != record["script"]:
            raise ValueError(f"Changed {script} script")
    for path, digest in read_json(out/"analysis.json")["input_sha256"].items():
        if sha(root/path) != digest:
            raise ValueError("Analysis inputs changed")
    original = read_json(ROOT/plan["source"])
    original.update({k:v for k,v in read_json(ROOT/plan["supplement"]).items() if v["method"]=="e2"})
    words = table(out/"words.csv")
    classes = [r["word"] for r in words]
    digest = {}
    with np.load(out/"confusion.npz") as cm, np.load(stress/"confusion.npz") as perturbed:
        for m in plan["methods"]:
            reference = np.zeros((len(classes),len(classes)),int)
            for fold in plan["folds"]:
                for seed in plan["seeds"]:
                    entry = original[run_key(m,seed,fold)]
                    preds = read_json((ROOT/entry["last_metrics"]).parent/"predictions.json")
                    for r in preds:
                        reference[classes.index(r["true_class"]),classes.index(r["predicted_class"])] += 1
            np.testing.assert_array_equal(reference,cm[m+"_"+m])
            np.testing.assert_allclose(reference.diagonal()/reference.sum(1),
                                       [float(r[m+"_"+m]) for r in words])
            if m in ("e6","e7","e8"):
                np.testing.assert_array_equal(reference,perturbed[m+"_1"])
                np.testing.assert_array_equal(cm[m+"_e6"],perturbed[m+"_0" if m!="e6" else m+"_1"])
            digest[m] = dict(predictions=int(reference.sum()),correct=int(reference.trace()))
        for name, matrix in perturbed.items():
            np.testing.assert_array_equal(matrix.sum(1),np.full(200,24))
    return digest


def plot(root):
    stress = table(root/"stress/stress.csv")
    methods = ["e6","e7","e8"]
    names = ["E6  固定区域","E7  学习区域","E8  学习区域＋软对称"]
    def scores(m, factor):
        return 100*np.array([float(r["top1"]) for r in stress
                             if r["net"] == m and r["factor"] == str(factor)]).reshape(12,2).mean(1)
    def distance(m):
        rows = table(root/"analysis/distances.csv")
        return np.array([float(r["ratio"]) for r in rows if r["split"]=="val"
                         and r["pool"]=="thirds" and r["method"]==m])
    font = next((f for f in ["Microsoft YaHei","SimHei","Noto Sans CJK SC"]
                 if f in {p.name for p in font_manager.fontManager.ttflist}), "sans-serif")
    plt.rcParams.update({"font.family":font,"font.size":11,"axes.unicode_minus":False,
                         "text.color":"#142f40","xtick.color":"#405666","ytick.color":"#213f50"})
    fig, axes = plt.subplots(1,2,figsize=(12.6,5.25),gridspec_kw={"width_ratios":[1.2,1]})
    fig.subplots_adjust(left=.165,right=.96,bottom=.24,top=.72,wspace=.31)
    fig.text(.035,.892,"模型依赖具体位置，调整区域边界带来的变化很小",fontsize=18,weight="bold")
    fig.text(.035,.81,"NationalCSL-DP   /   200 词   /   8 位开发人员   /   四折验证，3 个种子   /   第 50 轮",color="#496777")
    a,b=axes
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dce6e9",linewidth=.8)
        ax.tick_params(length=0,pad=6)
    a.set_title("替换位置后，Top-1 改变多少？",loc="left",pad=13,fontsize=13)
    a.axvline(0,color="#94a7ad",lw=1)
    for i,m in enumerate(methods):
        for j,(factor,color) in enumerate([("mean","#087f78"),(0,"#c55c20")]):
            if not j or i:
                y=2-i+(.15 if not j else -.15)
                value=(scores(m,factor)-scores(m,1)).mean()
                a.barh(y,value,height=.24,color=color,label=["替换为训练均值","换回固定几何"][j] if i==1 else None)
                a.text(value+(.07 if value < -1 else -.08),y,f"{value:+.2f}",
                       va="center",ha="left" if value < -1 else "right",
                       color="white" if value < -1 else color,fontsize=10,weight="bold")
    a.set(yticks=[2,1,0],yticklabels=names,xlim=(-3.6,.5),ylim=(-.46,2.5),xticks=[-3,-2,-1,0])
    a.set_xlabel("相对各自原模型的变化（百分点）",labelpad=7,color="#496777")
    a.legend(frameon=False,loc="upper left",bbox_to_anchor=(-.03,-.23),ncol=2,fontsize=10)
    b.set_title("同词距离与异词距离之比",loc="left",pad=13,fontsize=13)
    for i,m in enumerate(methods):
        v=distance(m)
        b.scatter(v,np.full(len(v),2-i),s=28,color="#95b9ca",alpha=.68,edgecolors="none")
        b.scatter(v.mean(),2-i,marker="D",s=58,color="#174a68")
        b.text(v.mean(),2-i+.19,f"{v.mean():.4f}",ha="center",fontsize=11,weight="bold")
    b.set(yticks=[2,1,0],yticklabels=["E6","E7","E8"],ylim=(-.46,2.5))
    b.set_xlabel("比值越低，同词相对越接近",labelpad=7,color="#496777")
    b.text(0,-.325,"浅点为各折结果，菱形为均值。固定几何与种子无关。",transform=b.transAxes,fontsize=9,color="#496777")
    with (root/"diagnosis.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--input")
    args = parser.parse_args()
    plan = read_config(args.config)
    root = output_path(args.input or plan["output"])
    digest = check(root,plan)
    plot(root)
    write_json(root/"verification.json",digest)
    print(digest)

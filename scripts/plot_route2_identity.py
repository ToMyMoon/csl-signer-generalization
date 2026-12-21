"""Draw the two different tasks on separate scales."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"experiments/results"
def read(file):
    with (DATA/file).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def main():
    ids={(r["method"],r["level"]):100*float(r["accuracy"]) for r in read("route2_identity/identity.csv")
         if r["probe"]=="linear"}
    recog={r["condition"]:100*float(r["top1"]) for r in read("route2_complete/accuracy.csv")}
    ink="#18354B"
    muted="#456071"
    teal="#007C70"
    blue="#335F99"
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":12,
                         "text.color":ink,"axes.labelcolor":ink,"xtick.color":muted,"ytick.color":ink})
    fig=plt.figure(figsize=(15.2,7.35))
    fig.text(.04,.9,"区域编码让位置线索更难用来认人，学习边界的额外作用很小",fontsize=21,weight="bold")
    fig.text(.04,.825,"8 位开发手语者    /    200 词    /    4 折 × 3 个种子    /    增强输入与双向 GRU",color=muted)
    fig.text(.04,.72,"A    从不同特征中辨认手语者",fontsize=15,weight="bold")
    fig.text(.686,.72,"B    原模型识别手语词",fontsize=15,weight="bold")
    fig.text(.04,.661,"跨词线性探针，二选一随机水平为 50%，越低越难认人",color=muted,fontsize=11)
    fig.text(.686,.661,"200 词 Top-1，越高越好",color=muted,fontsize=11)
    a=fig.add_axes([.168,.218,.446,.38])
    b=fig.add_axes([.687,.218,.248,.38])
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=10)
        ax.set_ylim(4.56,-.56)
        ax.grid(axis="x",color="#DFE7EB",lw=.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
        ax.axhspan(2.55,3.45,color="#ECF5F3",zorder=-2)
    a.set_xlim(49,80)
    a.set_xticks(range(50,81,5))
    a.axvline(50,ls="--",color=muted,lw=1.1)
    b.set_xlim(70.45,71.94)
    b.set_xticks([70.5,71,71.5])
    b.xaxis.set_major_formatter(PercentFormatter(100,decimals=1))
    names=["E3  连续坐标","E4  4×4 网格","E6  固定区域","E7  学习区域","E8  软对称"]
    a.set_yticks(range(5),names)
    b.set_yticks([])
    for i,key in enumerate(["e3","e4_g4","e6","e7","e8"]):
        name="s7_full_"+key
        for layer,off,color,marker,label in (("mean",-.15,teal,"o","仅位置通道均值"),
                                             ("pooled",.15,blue,"D","分类前完整特征")):
            score=ids[name,layer]
            a.scatter(score,i+off,s=58,marker=marker,c=color,label=label if i==0 else None)
            a.text(score+.62,i+off,f"{score:.2f}%",va="center",color=color,fontsize=10.5,weight="bold")
        score=recog[name]
        b.scatter(score,i,s=68,c=ink)
        b.text(score+.057,i,f"{score:.2f}%",va="center",weight="bold")
    a.legend(loc="center",bbox_to_anchor=(.43,-.29),frameon=False,ncol=2,fontsize=11)
    fig.text(.04,.035,"身份探针在识别器未见过的同两人之间区分，每次用 160 个词拟合，在另外 40 个词验证。右图横轴局部放大。",color=muted,fontsize=11)
    with (ROOT/"docs/figures/route2_identity.png").open("xb") as f:
        fig.savefig(f,format="png",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    main()

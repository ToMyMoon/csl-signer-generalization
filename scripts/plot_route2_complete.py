"""Render the corrected V2 comparisons from the small checked summary tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK = "#162F42"
MUTED = "#445D70"
TEAL = "#007967"
BLUE = "#3E6497"
ORANGE = "#A54221"


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save(fig, path):
    with path.open("xb") as stream:
        fig.savefig(stream,format="png",dpi=165,facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"experiments/results/route2_complete")
    parser.add_argument("--figures",type=Path,default=ROOT/"docs/figures")
    args = parser.parse_args()
    args.figures.mkdir(exist_ok=True,parents=True)
    scores={r["condition"]:r for r in rows(args.data/"accuracy.csv")}
    def pct(c):
        return 100*float(scores[c]["top1"])
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":MUTED,"ytick.color":INK,"font.size":12})
    fig=plt.figure(figsize=(14.4,7.6))
    fig.text(.045,.905,"运动特征修正后，识别提升来自哪里？",fontsize=24,weight="bold")
    fig.text(.045,.844,"V2 正面 200 词   /   8 位开发手语者   /   四折 × 3 个种子   /   第 50 轮验证 Top-1",color=MUTED,fontsize=13)
    fig.text(.045,.738,"A   同为 E8，分别更换输入与训练方案",weight="bold",fontsize=15)
    fig.text(.515,.738,"B   同用增强输入与新主干，比较位置表示",weight="bold",fontsize=15)
    a,b=fig.add_axes([.082,.235,.344,.412]),fig.add_axes([.637,.215,.29,.458])
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=10)
        ax.set_axisbelow(True)
    a.grid(axis="y",color="#DEE6EB")
    a.set_xlim(-.36,1.36)
    for title,keys,color,dy in [
        ("原始手形",["e8_full","s7_base_e8"],BLUE,-.75),
        ("增强运动特征",["s7_motion_stdgru_e8","s7_full_e8"],TEAL,.78)
    ]:
        y=[pct(c) for c in keys]
        a.plot([0,1],y,marker="o",lw=2.7,ms=9,color=color,label=title)
        for i,value in enumerate(y):
            a.text(i,value+dy,f"{value:.2f}%",ha="center",va="bottom" if dy>0 else "top",color=color,weight="bold")
    a.margins(y=.25)
    a.set_xticks([0,1],["原 GRU 方案","新双向 GRU 方案"])
    a.yaxis.set_major_formatter("{x:g}%")
    a.legend(loc="center",bbox_to_anchor=(.51,-.26),ncol=2,frameon=False,fontsize=11)
    labels={"noregion":"无额外区域","e3":"E3  连续坐标","e4_g4":"E4  4×4 网格",
            "e6":"E6  固定区域","e7":"E7  学习区域","e8":"E8  软对称"}
    limits=[]
    for i,(m,label) in enumerate(labels.items()):
        key="s7_full_"+m
        center=pct(key)
        values=[float(scores[key]["seed"+str(j)])*100 for j in range(3)]
        limits.extend(values)
        color=TEAL if m=="e7" else BLUE if m=="e6" else MUTED
        b.plot([min(values),max(values)],[i,i],lw=3,color=color,alpha=.45)
        b.scatter(values,[i]*3,s=34,edgecolors=color,facecolors="white",zorder=3)
        b.scatter([center],[i],s=75,c=color,marker="D",zorder=4)
        b.text(1.04,i,f"{center:.2f}%",transform=b.get_yaxis_transform(),va="center",color=color,weight="bold")
    b.set_yticks(range(6),list(labels.values()))
    b.set_ylim(5.5,-.5)
    b.set_xlim(np.floor(min(limits)-.3),np.ceil(max(limits)+.3))
    b.xaxis.set_major_formatter("{x:g}%")
    b.grid(axis="x",color="#DEE6EB")
    fig.text(.515,.116,"空心点为三个种子的四折均值，实心菱形为三种子均值。",fontsize=11,color=MUTED)
    fig.text(.045,.042,"新方案同时调整主干、池化及训练策略。每个条件对相同的 1,600 段序列验证三次，未使用 06、07 号。",fontsize=11,color=MUTED)
    save(fig,args.figures/"route2_complete.png")

    table=rows(args.data/"signer_deltas.csv")
    comparisons=[("e7","e6","E7 − E6"),("e8","e7","E8 − E7"),("e7","noregion","E7 − 无区域"),
                 ("e7","e3","E7 − E3"),("e7","e4_g4","E7 − E4")]
    persons=sorted({r["signer"] for r in table})
    by_key={(r["a"],r["b"],r["signer"]):float(r["delta_pp"]) for r in table}
    values=np.array([[by_key["s7_full_"+x,"s7_full_"+y,p] for p in persons] for x,y,_ in comparisons])
    fig=plt.figure(figsize=(14.4,6.7))
    fig.text(.045,.89,"换一位手语者，区域表示的收益是否一致？",fontsize=23,weight="bold")
    fig.text(.045,.805,"增强运动特征与新主干   /   每人 200 个词 × 3 个种子   /   验证 Top-1 差值（百分点）",fontsize=13,color=MUTED)
    ax=fig.add_axes([.17,.175,.705,.53])
    cmap=LinearSegmentedColormap.from_list("paired",["#DC8256","#FAFBFC","#52BBA7"])
    mx=max(float(np.abs(values).max()),1)
    ax.imshow(values,cmap=cmap,norm=TwoSlopeNorm(0,-mx,mx),aspect="auto")
    ax.spines[:].set_visible(False)
    ax.set_xticks(range(8),[s[-2:]+" 号" for s in persons])
    ax.set_yticks(range(len(values)),[s for _,_,s in comparisons])
    ax.tick_params(length=0,pad=11)
    ax.xaxis.tick_top()
    ax.text(8.1,-1,"整体",ha="center",va="center",color=MUTED)
    for i,vals in enumerate(values):
        for j,value in enumerate([*vals,vals.mean()]):
            ax.text(j if j<8 else 8.1,i,f"{value:+.2f}" if abs(value)>.001 else "0.00",
                    va="center",ha="center",weight="bold" if j==8 else "normal")
    fig.text(.045,.063,"绿色表示前者识别率更高，橙色表示后者更高。相同折内的两位手语者共享训练模型。",fontsize=11,color=MUTED)
    save(fig,args.figures/"route2_signers.png")


if __name__=="__main__":
    main()

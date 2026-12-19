"""Plot matched development effects and direct gradient measurements."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_temporal_regions import PLAN, checked_root

COLORS = {"e6":"#455467", "e7":"#0b8176", "e8":"#bf5527"}
INK = "#162e41"


def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    root,plan = checked_root(parser.parse_args().config)
    accuracy = {r["method"]:float(r["top1"])*100 for r in read(root/"summary/accuracy.csv")}
    contrasts = {r["contrast"]:r for r in read(root/"summary/contrasts.csv")}
    gradient = read(root/"gradients/summary.csv")
    plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"font.size":11,
                         "axes.unicode_minus":False,"text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":INK,"ytick.color":INK,"axes.titleweight":"bold"})
    fig,axes = plt.subplots(1,3,figsize=(14.6,5.3))
    fig.subplots_adjust(left=.055,right=.97,top=.728,bottom=.235,wspace=.32)
    fig.text(.035,.895,"时间窗口会影响区域学习吗？",fontsize=21,fontweight="bold")
    fig.text(.035,.81,"200 词  /  8 位开发手语者  /  4 折  /  3 个随机种子                         E6 固定区域           E7 学习区域           E8 学习区域 + 左右对称约束",fontsize=12)
    a,b,c = axes
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",lw=.7,color="#dbe1e6")
        ax.set_axisbelow(True)
    a.set_title("A    跨人验证 Top-1",loc="left",pad=13)
    a.set_xticks(range(3),["全程","等长居中","抬手窗口"])
    a.yaxis.set_major_formatter(PercentFormatter(100,1))
    for i,m in enumerate(COLORS):
        x = np.arange(3)+(i-1)*.115
        y = [accuracy[m+"_"+w] for w in plan["windows"]]
        a.plot(x,y,marker="o",ms=7,color=COLORS[m],label=m.upper(),lw=2)
    a.margins(x=.13,y=.16)
    a.legend(loc="lower center",bbox_to_anchor=(.5,-.35),ncol=3,frameon=False,handlelength=1)
    b.set_title("B    Top-1 变化（百分点）",loc="left",pad=13)
    b.axhline(0,lw=1.3,color=INK)
    b.set_xticks([.5,3.5],["抬手相对全程\n扣除 E6 的变化","只阻断窗外梯度\n相对全程"])
    for method,offset in (("e7",0),("e8",1)):
        for x,term in [(offset,method+"-e6_height-full"),(3+offset,method+"_stop-full")]:
            row = contrasts[term]
            y = float(row["pp"])
            color = COLORS[method]
            b.scatter(x+np.array([-.15,0,.15]),[float(row[f"seed_{s}"]) for s in plan["seeds"]],
                      facecolors="white",edgecolors=color,linewidths=1.6,s=45)
            b.plot([x-.29,x+.29],[y,y],lw=3,color=color)
            label_y = {0:1.4, 1:-1.13, 3:1.05, 4:-2.15}[x]
            b.text(x,label_y,f"{y:+.2f}",ha="center",va="bottom",color=color,fontweight="bold",
                   bbox=dict(boxstyle="round,pad=.08",facecolor="white",edgecolor="none",alpha=.82))
    b.set_xlim(-.7,4.7)
    b.margins(y=.19)
    c.set_title("C    窗外 / 窗内梯度范数",loc="left",pad=13)
    for m in ("e7","e8"):
        rows = [r for r in gradient if r["model"]==m and r["unit"]=="batch" and r["block"]=="all"]
        x = [int(r["epoch"]) for r in rows]
        y = [float(r["outside_norm_ratio"])*100 for r in rows]
        c.plot(x,y,marker="o",ms=7,lw=2,color=COLORS[m])
        c.text(52,y[-1],f"{y[-1]:.2f}%",color=COLORS[m],va="center",fontweight="bold")
    c.set(xlim=(-3,65),ylim=(0,5),xticks=plan["gradient_epochs"],xlabel="训练轮次")
    c.yaxis.set_major_formatter(PercentFormatter(100,0))
    fig.text(.035,.041,"B 中空心点代表单个种子，横线代表三种子均值。C 为批次平均范数之比，第 10、25 轮仅使用种子 0。抬手窗口按手部高度估计。",fontsize=11,color="#425769")
    fig.savefig(root/"temporal_results.png",dpi=155)


if __name__ == "__main__":
    main()

"""Validate all 84 runs and summarize paired development-only comparisons."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with path.open(encoding="utf-8-sig") as f:
        return json.load(f)


def csv_file(path, rows):
    with path.open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root):
    info = load(root/"index.json")
    spec = info["plan"]
    positions = load(root/"positions.json")
    methods,words = list(spec["conditions"]),info["classes"]
    review = set(spec["review"])
    matrices = {m:np.zeros((len(words),len(words)),dtype=int) for m in methods}
    paired, personal = [], []
    baseline_matches = 0
    for fold in spec["folds"]:
        ids = info["splits"][str(fold)]["val"]["ids"]
        people = np.array([v.split("/")[0] for v in ids])
        target = np.array([info["targets"][v] for v in ids])
        checked = np.array([info["labels"][words[i]] in review for i in target])
        if checked.sum()!=16 or len(ids)!=400:
            raise ValueError("Expected eight reviewed words and two validation participants")
        for seed in spec["seeds"]:
            ref = np.load(root/f"e6_s{seed}_f{fold}/scores.npy").argmax(1)
            for m in methods:
                name = f"{m}_s{seed}_f{fold}"
                folder = root/name
                r = load(folder/"result.json")
                fit = load(folder/"training.json")
                if len(fit["history"])!=spec["epoch"] or r["epoch"]!=spec["epoch"]:
                    raise ValueError("Wrong epoch")
                if m=="e6":
                    baseline_matches += int(r["identical_weights"])
                score = np.load(folder/"scores.npy")
                pred = score.argmax(1)
                frozen = np.load(root/"frozen"/(name+".npy")).argmax(1)
                cm = np.zeros_like(matrices[m])
                np.add.at(cm,(target,pred),1)
                np.testing.assert_array_equal(cm,r["confusion_matrix"])
                np.testing.assert_array_equal(cm.sum(1),np.full(len(words),2))
                matrices[m] += cm
                ok = pred==target
                base = ref==target
                np.testing.assert_allclose(ok.mean(),r["top1"])
                np.testing.assert_allclose(ok.mean(),fit["history"][-1]["validation_top1"])
                top5 = (np.argsort(-score,axis=1,kind="stable")[:,:5]==target[:,None]).any(1)
                np.testing.assert_allclose(top5.mean(),r["top5"])
                paired.append(dict(method=m,fold=fold,seed=seed,top1=ok.mean(),top5=top5.mean(),
                    delta=ok.mean()-base.mean(),frozen=(frozen==target).mean(),
                    rescued=int((ok & ~base).sum()),lost=int((base & ~ok).sum()),
                    review8=ok[checked].mean(),other192=ok[~checked].mean(),
                    train1=fit["final_train_top1"],ce=r["ce"],runtime=r["seconds"]))
                for person in sorted(set(people)):
                    p = people==person
                    personal.append(dict(method=m,fold=fold,seed=seed,signer=person,
                        top1=ok[p].mean(),top5=top5[p].mean(),delta=ok[p].mean()-base[p].mean()))
    if baseline_matches!=12:
        raise ValueError("Not all E6 weights are identical to source")
    signer_rows,summary,classes = [],[],[]
    for m in methods:
        runs = [v for v in paired if v["method"]==m]
        def series(key):
            return np.array([v[key] for v in runs]).reshape(len(spec["folds"]),len(spec["seeds"]))
        ds = series("delta")
        positive = 0
        for person in sorted({p["signer"] for p in personal}):
            matched = [p for p in personal if p["signer"]==person and p["method"]==m]
            if len(matched)!=len(spec["seeds"]):
                raise ValueError("Duplicate or missing participant")
            means = {k:np.mean([p[k] for p in matched]) for k in ("top1","top5","delta")}
            positive += int(means["delta"]>1e-10)
            signer_rows.append(dict(method=m,signer=person,**means))
        pos = positions["controls"][m]
        totals = {k:series(k).mean() for k in ("train1","top1","top5","ce","frozen","review8","other192")}
        summary.append(dict(method=m,**totals,seed_sd=series("top1").mean(0).std(ddof=1),
             delta=ds.mean(),delta_sd=ds.std(ddof=1),positive_runs=int((ds>0).sum()),
             positive_signers=positive,positive_folds=int((ds.mean(1)>1e-10).sum()),
             fold_delta_min=ds.mean(1).min(),fold_delta_max=ds.mean(1).max(),
             flips_to_correct=int(series("rescued").sum()),flips_to_wrong=int(series("lost").sum()),
             location_hits=pos["all"]["hit"],mean_mass=pos["all"]["mass"]))
    for i,c in enumerate(words):
        row = dict(word=c,gloss=info["labels"][c])
        for m in methods:
            cm = matrices[m]
            if cm[i].sum()!=24:
                raise ValueError("Each class needs 8 signers x 3 seeds")
            row[m] = cm[i,i]/cm[i].sum()
        classes.append(row)
    out = root/"report"
    out.mkdir(exist_ok=False)
    for name,rows in [("runs",paired),("summary",summary),("signers",signer_rows),
                      ("signer_seed",personal),("words",classes)]:
        csv_file(out/(name+".csv"),rows)
    np.savez_compressed(out/"confusion.npz",**matrices)
    for row in summary:
        print(row["method"],"  ".join(f"{key}={row[key]:.4f}" for key in
              ("top1","top5","delta","positive_runs","positive_signers","frozen","location_hits")))
    return summary,signer_rows


def plot(root, summary, signers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = next((f for f in ["Microsoft YaHei","SimHei","Noto Sans CJK SC"]
                 if f in {p.name for p in font_manager.fontManager.ttflist}),"sans-serif")
    plt.rcParams.update({"font.family":font,"font.size":11,"axes.unicode_minus":False,
                         "text.color":"#152f43","xtick.color":"#476171","ytick.color":"#244658"})
    names = dict(fill="脸部锚点插值",overlap="重叠区域重评分",neutral="降低中性权重",
                 hand="筛选动作手",time="筛选动作时段",joint="五项组合")
    rows = [r for r in summary if r["method"]!="e6"]
    fig,(a,b)=plt.subplots(1,2,figsize=(12.8,6.4),gridspec_kw={"width_ratios":[1,1.85]})
    fig.subplots_adjust(left=.155,right=.93,bottom=.21,top=.75,wspace=.24)
    fig.text(.035,.9,"位置编码和跨人识别的变化",fontsize=20,weight="bold")
    fig.text(.035,.826,"NationalCSL-DP V2    /    200 词    /    8 位开发手语者    /    四折验证、3 个种子    /    第 50 轮",color="#526e7c")
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#dae5ea")
        ax.set(ylim=(-.6,len(rows)-.4))
    a.set_title("选定帧的目标部位命中数",loc="left",pad=14,fontsize=13)
    b.set_title("相对 E6 的跨人识别 Top-1 变化（百分点）",loc="left",pad=14,fontsize=13)
    a.set(yticks=range(6),yticklabels=[names[r["method"]] for r in rows[::-1]],xlim=(0,43),xticks=[0,10,20,30,40])
    b.set(yticks=[])
    a.axvline(30,ls="--",color="#284d64",lw=1.4)
    b.axvline(0,color="#496579",lw=1.2)
    for i,r in enumerate(rows[::-1]):
        n=r["location_hits"]
        a.barh(i,n,color="#4b839a",height=.49)
        a.text(n+1,i,f"{n} / 64",va="center",fontsize=10)
        vals=[100*p["delta"] for p in signers if p["method"]==r["method"]]
        b.plot([min(vals),max(vals)],[i,i],color="#c6d6df",lw=2)
        b.scatter(vals,[i]*len(vals),s=35,color="#a3bdcd",alpha=.88)
        delta=100*r["delta"]
        b.scatter(delta,i,marker="D",s=73,color="#00796f" if delta>=0 else "#b54f2b",zorder=4)
        b.text(delta,i+.225,f"{delta:+.2f}",ha="center",va="bottom",fontsize=10,weight="bold")
    b.margins(x=.1)
    fig.text(.035,.093,"左图虚线为 E6 的 30 次命中。8 个词各选一帧／人，目标部位是视觉复核的代理标签。",fontsize=10,color="#526e7c")
    fig.text(.035,.044,"右图浅点为各人三种子的平均变化，菱形为 8 人均值，线段为人员范围。各项都与相同人员、相同种子的 E6 配对。",fontsize=10,color="#526e7c")
    with (root/"report/controls.png").open("xb") as stream:
        fig.savefig(stream,dpi=150)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=ROOT/"configs/location_controls_v2.yaml")
    args = parser.parse_args()
    root = ROOT/yaml.safe_load(args.config.read_text(encoding="utf-8"))["output"]
    plot(root,*summarize(root))

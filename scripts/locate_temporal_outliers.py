"""Post-hoc review list. Group the same clip across all folds in which it was trained."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.train_temporal_regions import PLAN, checked_root, Study, key
from scripts.audit_location_controls import save_rows
from src.features.learnable_regions import PAIRED, UNPAIRED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    root,p = checked_root(parser.parse_args().config)
    st = Study(root)
    dest = root/"gradients"
    samples = st.meta["ids"]
    hand = ["arm","other_hand"]
    regions = [*UNPAIRED,*(r+"_"+side for r in PAIRED for side in ("left","right"))]
    labels = [r+"_"+axis for r in regions for axis in ("dx","dy","log_width","log_height")]+hand
    rows = []
    for m in ("e7","e8"):
        mass = np.zeros(len(samples))
        count = np.zeros(len(samples))
        coords = np.zeros((len(samples),len(labels)))
        for f in p["folds"]:
            for s in p["seeds"]:
                with np.load(dest/(key(m,"full",s,f)+f"_ep{p['epoch']}.npz")) as z:
                    ids = z["ids"]
                    np.testing.assert_array_equal(ids,st.split(f,"train"))
                    outside = z["vectors"][:,0]+z["vectors"][:,2]
                    mass[ids] += np.linalg.norm(outside,axis=1)
                    count[ids] += 1
                    coords[ids] += abs(outside)
        assert np.all(count == 9)
        weight = mass/mass.sum()
        order = np.argsort(-weight,kind="stable")
        print(m,"top 1% share",weight[order[:len(order)//100]].sum())
        for rank,i in enumerate(order,1):
            sid = samples[i]
            word = st.meta["classes"][st.meta["targets"][sid]]
            keep = np.flatnonzero(st.windows["height"][i].numpy())
            rows.append(dict(model=m,rank=rank,sample_id=sid,word=st.meta["labels"][word],
                             start_zero_based=keep[0],end_inclusive=keep[-1],
                             length=int(st.windows["full"][i].sum()),outside_norm_sum=mass[i],
                             share=weight[i],largest_parameter=labels[coords[i].argmax()] if mass[i] else ""))
    save_rows(dest/"clips.csv",rows)


if __name__=="__main__":
    main()

"""Describe the observed hands and fixed E6 inputs inside/outside the height window."""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_temporal_regions import PLAN, Study, checked_root
from scripts.audit_location_controls import save_rows
from src.features.gruber_regions import REGIONS, hand_representatives


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=PLAN)
    root,plan = checked_root(parser.parse_args().config)
    study = Study(root)
    _,cfg,_ = study.model("e6",0,1)
    ok = hand_representatives(study.raw,cfg["representation"]["geometry_epsilon"])[-1]
    x = study.fixed.reshape(*ok.shape,len(REGIONS))
    windows = dict(study.windows)
    windows["outside"] = windows["pre"] | windows["post"]
    rows = []
    for name,mask in windows.items():
        valid = ok[mask]
        total = x[mask]
        active = total[valid]
        mass = active.double().mean(0).tolist()
        row = dict(window=name,clips=int(mask.any(1).sum()),frames=int(mask.sum()),
                   no_hand=int((~valid.any(1)).sum()),observed_slots=int(valid.sum()),
                   observed_no_mass=int((active.sum(-1)==0).sum()),
                   observed_neutral_99=int((active[:,0]>=.99).sum()),
                   observed_no_non_neutral=int((active[:,1:].sum(-1)==0).sum()),
                   both_neutral_99=int((total[:,:,0]>=.99).all(1).sum()),
                   **dict(zip(REGIONS,mass)))
        print(name, row["frames"], row["no_hand"], row["observed_slots"], row["observed_no_mass"],
              row["observed_neutral_99"],row["both_neutral_99"], round(mass[0],5))
        rows.append(row)
    save_rows(root/"frames.csv",rows)


if __name__=="__main__":
    main()

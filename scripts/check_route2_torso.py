"""Sensitivity to a cross-fitted vertical trunk-to-shoulder ratio on the V2 development pool."""
from pathlib import Path
import sys
from itertools import product
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_route2_identity import DEFAULT, Study, suite, trainer, splits, read_config, read_json, sha
from scripts.route2_probe_tools import probe
from scripts.summarize_route2_complete import save
from scripts.summarize_route2_identity import group_by,total
from src.features.motion_and_interpolation import interpolate_raw_batch,build_non_region_motion_features
from src.features.representations import hand_shape,image_centers,position_representation
from src.features.fast_region_cache import FastRegionCache
from src.features.gruber_regions import GruberRegionEncoder


def torso(raw):
    pose=raw["pose_xyz"]
    shoulder=pose[:,:,[11,12],:2]
    width=torch.linalg.vector_norm(shoulder[:,:,0]-shoulder[:,:,1],dim=-1)
    length=pose[:,:,[23,24],1].mean(-1)-shoulder[...,1].mean(-1)
    valid=raw["time_mask"]&raw["pose_mask"][:,:,[11,12,23,24]].all(-1)&(width>1e-4)&(length>0)
    ratio=torch.where(valid,length/width.clamp_min(1e-4),torch.nan)
    med=ratio.nanmedian(1).values.numpy()
    assert np.isfinite(med).all() and med.min()>0
    return med


def calibrate_scale(ratio,owners,tr,va,group):
    assert set(owners[tr]).isdisjoint(owners[va])
    ref=np.median([np.median(ratio[tr[owners[tr]==p]]) for p in np.unique(owners[tr])])
    factor=np.empty(len(va),dtype=np.float32)
    for who in np.unique(owners[va]):
        who_mask=owners[va]==who
        for g in np.unique(group):
            factor[who_mask & (group==g)] = ref/np.median(ratio[va[who_mask & (group!=g)]])
    return torch.from_numpy(factor)


def adjust(raw,gain):
    """Use the same vertical factor for hand centers and body anchors. Keep each hand rigid."""
    change=gain[:,None]-1.
    pose=raw["pose_xyz"]
    neck=pose[:,:,[11,12],1].mean(-1)
    out=dict(raw)
    for key,mask in (("pose_xyz","pose_mask"),("face_xy","face_mask")):
        out[key]=raw[key].clone()
        dy=(raw[key][...,1]-neck[...,None])*change[...,None]
        # Preserve the reference segment even if the shoulders are tilted.
        if key=="pose_xyz":
            dy[:,:,[11,12]]=0.
        out[key][...,1]+=torch.where(raw[mask],dy,0.)
    _,valid=hand_shape(raw,1e-4)
    center,good=image_centers(raw,valid)
    dy=(center[...,1]-neck[...,None])*change[...,None]
    out["hand_xyz"]=raw["hand_xyz"].clone()
    out["hand_xyz"][...,1]+=torch.where(good[...,None]&raw["hand_mask"],dy[...,None],0.)
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cfg=read_config(DEFAULT)
    settings=read_config(ROOT/cfg["reference"])["probe"]
    root=ROOT/cfg["source"]
    manifest=read_json(root/"manifest.json")
    plan=manifest["plan"]
    assert sha(root/"shared.pt")==manifest["cache"] and suite.provenance(suite.CONFIG,plan)==manifest["source"]
    suite.init_worker(root)
    env=suite.ENV
    suite.validate(env)
    raw,_=interpolate_raw_batch(Study(ROOT/plan["temporal_study"]).raw,max_gap=3)
    ratio=torso(raw)
    owners=np.array([k.split("/")[0] for k in env.meta["ids"]])
    rows,profiles=[],[]
    for f in plan["folds"]:
        va,tr=env.split(f,"val"),env.split(f,"train")
        people,y,null,groups=splits([env.meta["ids"][i] for i in va],f,cfg,settings)
        gain=calibrate_scale(ratio,owners,tr,va,groups[0])
        measures=probe(ratio[va,None],y,null[:,:1],groups[0],settings["ridge"],cfg["rbf_ridge"])
        for who in people:
            m=owners[va]==who
            profiles.append(dict(fold=f,signer=who,median=np.median(ratio[va][m]),
                 factor=float(gain[m].mean()),linear=measures["linear"][m,0].mean(),
                 rbf=measures["rbf"][m,0].mean()))
        local={k:v[va] for k,v in raw.items() if k!="target"}
        anchor=GruberRegionEncoder(smooth=True,softness=.1,epsilon=1e-8,palm_epsilon=1e-4)
        for name,factor in (("original",torch.ones_like(gain)),("align",gain),("reverse",1/gain)):
            variant=adjust(local,factor)
            motion,_=build_non_region_motion_features(variant,use_interpolation=False)
            # The first 306 features are local. The last two record original interpolation.
            motion[...,:306]=env.enriched_non_region[va,:,:306]
            motion[...,326:]=env.enriched_non_region[va,:,326:]
            if name=="original":
                torch.testing.assert_close(motion,env.enriched_non_region[va],rtol=0,atol=0)
            positions={}
            for abbr in ("e3","e4_g4"):
                z=position_representation(plan["positions"][abbr]).transform(variant)[...,168:]
                positions["s7_full_"+abbr]=torch.nn.functional.pad(z,(0,24)) if abbr=="e3" else z
            cache=FastRegionCache(variant,anchor)
            for key,s in product([k for k in plan["conditions"] if k.startswith("s7_full_")],plan["seeds"]):
                folder=root/"runs"/trainer.job_key(key,s,f)
                spec=plan["conditions"][key]
                model=trainer.build_condition_model(spec,len(env.classes),s)
                state=torch.load(folder/"epoch50.pt",map_location="cpu",weights_only=True)
                assert state["job"]==[key,s,f] and state["epoch"]==50
                model.load_state_dict(state["model"])
                model.eval()
                seq=motion
                if spec["region"]!="none":
                    z=positions.get(key)
                    if z is None:
                        z=cache.region_vectors(model.encoder if model.encoder is not None else anchor,
                            torch.arange(len(va)),motion.size(1)).flatten(2)
                    seq=torch.cat((motion,z),dim=-1)
                scores=[]
                for a in range(0,len(va),plan["batch_size"]):
                    part=slice(a,a+plan["batch_size"])
                    end=int(env.lengths[va[part]].max())
                    scores.append(model.backbone(seq[part,:end],env.time_mask[va[part],:end]).numpy())
                scores=np.concatenate(scores)
                prior=np.load(folder/"scores.npy",allow_pickle=False)
                if name=="original":
                    np.testing.assert_array_equal(scores,prior)
                truth=env.target[va].numpy()
                guess=scores.argmax(1)
                before=prior.argmax(1)
                for who in people:
                    ids=owners[va]==who
                    rows.append(dict(method=key,seed=s,fold=f,mode=name,signer=who,n=int(ids.sum()),
                         hits=int((ids&(guess==truth)).sum()),flips=int((ids&(guess!=before)).sum()),
                         gains=int((ids&(guess==truth)&(before!=truth)).sum()),
                         losses=int((ids&(guess!=truth)&(before==truth)).sum())))
            print("fold",f,name,flush=True)
    out=ROOT/"experiments/results/route2_identity"
    summary=[]
    for (key,mode),part in group_by(rows,"method","mode").items():
        rates=[total(v,"hits")/600 for v in group_by(part,"signer").values()]
        assert len(rates)==8 and total(part,"n")==4800
        summary.append(dict(method=key,mode=mode,top1=np.mean(rates),signer_sd_pp=np.std(rates)*100,
               range_pp=np.ptp(rates)*100,flips=total(part,"flips"),gains=total(part,"gains"),
               losses=total(part,"losses"),delta_pp=(total(part,"gains")-total(part,"losses"))/48))
    save(out/"torso.csv",summary)
    save(out/"torso_profiles.csv",profiles)
    save(out/"torso_runs.csv",rows)


if __name__=="__main__":
    main()

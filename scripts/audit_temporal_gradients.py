"""Split full-sequence CE gradients by frame, preserving all recurrent dependencies."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.train_temporal_regions import PLAN, Study, checked_root, key, load_weights, write_json, sha
from scripts.temporal_inputs import position

PHASES = ("pre", "height", "post")


def frame_gradients(model, b):
    mask = b["time_mask"]
    z = position(model, b)
    logits = model.backbone(torch.cat((b["shape"], z), -1), mask)
    loss = F.cross_entropy(logits, b["target"])
    upstream, = torch.autograd.grad(loss, z, retain_graph=True)
    params = dict(model.encoder.named_parameters())
    direct = torch.cat([g.flatten() for g in torch.autograd.grad(loss, tuple(params.values()))])
    # The encoder is frame-local. Only the downstream Jacobian needs the full video.
    def contract(p, frame, adjoint):
        x = torch.func.functional_call(model.encoder, p, ({k:v[None,None] for k,v in frame.items()},))
        return (x[0,0,-adjoint.numel():] * adjoint).sum()

    frames = {k:v[mask] for k,v in b.items() if k not in ("target", "shape", "fixed", "keep")}
    gradients = torch.vmap(torch.func.grad(contract), in_dims=(None, 0, 0))(
        {k:v.detach() for k,v in params.items()}, frames, upstream[mask])
    result = direct.new_zeros((*mask.shape, direct.numel()))
    result[mask] = torch.cat([gradients[k].flatten(start_dim=1) if params[k].ndim
                              else gradients[k][:,None] for k in params], dim=1)
    return result, direct


def audit(study, m, s, f, epoch, probe=False):
    directory = study.root/"gradients"
    directory.mkdir(exist_ok=True)
    job = (m,"full",s,f)
    dest = directory/(key(*job)+f"_ep{epoch}")
    digest = sha(Path(__file__))
    if not probe and dest.with_suffix(".json").exists():
        from scripts.temporal_inputs import read_json
        meta = read_json(dest.with_suffix(".json"))
        if digest != meta["code"] or sha(dest.with_suffix(".npz")) != meta["data"]:
            raise ValueError("Different gradient code or data")
        return
    start = time.perf_counter()
    model,cfg,entry = study.model(m,s,f)
    load_weights(study,model,entry,job,epoch)
    model.eval()
    ids = study.split(f,"train")
    bs = cfg["training"]["batch_size"]
    prior = torch.autograd.grad(sum(model.encoder.regularizers()), tuple(model.encoder.parameters()))
    reg = torch.cat([g.flatten() for g in prior]).numpy()
    assert reg.size == 62
    counts, vectors, direct_norms, errors = [], [], [], []
    for offset in range(0, len(ids), bs):
        sub = ids[offset:offset+bs]
        b = study.batch(sub,"full")
        frame, direct = frame_gradients(model,b)
        masks = torch.stack([study.windows[w][sub,:frame.size(1)] for w in PHASES], -1)
        assert torch.equal(masks.sum(-1), b["time_mask"].long())
        parts = torch.bmm(masks.transpose(1,2).double(), frame.double())
        summed = parts.sum((0,1))
        torch.testing.assert_close(summed, direct.double(), rtol=1e-4, atol=2e-5)
        errors.append(float((summed-direct).abs().max()))
        if probe:
            print("Probe", parts.shape, errors[-1], direct.norm().item(),flush=True)
            return
        counts.append(masks.sum(1).numpy())
        vectors.append(parts.numpy()*len(sub))  # per-clip CE, undo the batch average
        direct_norms.append(float(direct.norm()))
    data = dest.with_suffix(".npz")
    np.savez_compressed(data, ids=ids, counts=np.concatenate(counts), vectors=np.concatenate(vectors),
                        reg=reg, direct_norms=direct_norms, errors=errors)
    elapsed = time.perf_counter()-start
    write_json(dest.with_suffix(".json"), dict(job=job,epoch=epoch,phases=PHASES,batch_size=bs,
               parameters=list(dict(model.encoder.named_parameters())),seconds=elapsed,
               code=digest,data=sha(data),max_error=max(errors)))
    print(dest.name, "max error", max(errors), round(elapsed,2), "seconds", flush=True)


def grid(p):
    for s in p["seeds"]:
        for f in p["folds"]:
            for m in ("e7","e8"):
                for ep in p["gradient_epochs"]:
                    if ep in (0,p["epoch"]) or s in p["trajectory_seeds"]:
                        yield m,s,f,ep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PLAN)
    parser.add_argument("--epochs", type=int, nargs="+")
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    root,p = checked_root(args.config)
    st = Study(root)
    for job in grid(p):
        if args.epochs is None or job[-1] in args.epochs:
            audit(st,*job,probe=args.probe)
            if args.probe:
                return


if __name__ == "__main__":
    main()

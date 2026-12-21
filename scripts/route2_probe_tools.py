"""Diagnostics on paired held-out signers. No fitting on a probe validation word."""
import numpy as np
import torch

from scripts.probe_development_signers import targets


def splits(ids, fold, cfg, settings):
    samples = [dict(signer_id=k.split("/")[0], class_id=k.split("/")[-1]) for k in ids]
    people, y, shuffled, main = targets(samples,settings,fold)
    words = np.array([r["class_id"] for r in samples])
    unique, index = np.unique(words,return_inverse=True)
    rng = np.random.default_rng(settings["negative_control_seed"]+fold)
    null = y[:,None]*rng.choice([-1,1],size=(cfg["permutations"],len(unique))).T[index]
    assert np.array_equal(shuffled,null[:,0])
    groups = [main] + [targets(samples,{**settings,"word_seed":s},fold)[3]
                       for s in cfg["extra_word_seeds"]]
    for g in groups:
        for k in np.unique(g):
            assert set(words[g==k]).isdisjoint(words[g!=k])
            assert len(words[g==k])==2*len(unique)//settings["word_folds"]
            assert not null[g==k].sum(0).any()
    return people, y, null, groups


def probe(x, y, null, groups, ridge, rbf_ridge, quality=None, rbf=True):
    """Ridge and median-bandwidth Gaussian kernel ridge. Fit scaling on other words only."""
    x = np.asarray(x,dtype=np.float64)
    assert np.isfinite(x).all() and len(y)==len(x)==len(groups)
    labels = np.column_stack((y,null))
    scores = {"linear":np.empty_like(labels,dtype=float)}
    if rbf:
        scores["rbf"] = np.empty_like(labels,dtype=float)
    for group in np.unique(groups):
        test = groups==group
        train = ~test
        assert not labels[train].sum(0).any()
        inputs = x
        if quality is not None:
            cov = np.column_stack((np.ones(len(x)),quality))
            beta = np.linalg.lstsq(cov[train],x[train],rcond=None)[0]
            inputs = x-cov@beta
        fitted = inputs[train]
        sd = fitted.std(0)
        z = (inputs-fitted.mean(0))/np.where(sd>1e-8,sd,1.)
        a,b = z[train],z[test]
        n,d = a.shape
        if d<=n:
            weights = np.linalg.solve(a.T@a+n*ridge*np.eye(d), a.T@labels[train])
            scores["linear"][test] = b@weights
        else:
            weights = np.linalg.solve(a@a.T+n*ridge*np.eye(n),labels[train])
            scores["linear"][test] = (b@a.T)@weights
        if rbf:
            squared = (z*z).sum(1)
            dist = np.maximum(squared[:,None]+squared[train][None,:]-2*(z@a.T),0)
            width = np.median(dist[train][np.triu_indices(n,1)])
            ker = np.exp(-dist/max(float(width),1e-8))
            weights = np.linalg.solve(ker[train]+n*rbf_ridge*np.eye(n),labels[train])
            scores["rbf"][test] = ker[test]@weights
    return {k:np.where(v>=0,1,-1)==labels for k,v in scores.items()}


def pool(x,mask,bins):
    """Temporal block means over all real frames, in chronological order."""
    n = mask.sum(1,keepdim=True)
    t = torch.arange(mask.shape[1])[None,:]
    block = t*bins//n
    values = []
    for b in range(bins):
        valid = (block==b)&mask
        assert (valid.sum(1)>0).all()
        values.append((x*valid[...,None]).sum(1)/valid.sum(1,keepdim=True))
    return torch.cat(values,dim=1).numpy()


def rank_gain(base, position):
    """Leave out one of six recognition TRAIN signers, never the two validation signers."""
    n,w,_ = base.shape
    assert position.shape[:2]==(n,w)
    ranks = []
    for i in range(n):
        def costs(block):
            fit = np.delete(block,i,axis=0).astype(np.float64)
            ref = fit.mean(0)
            q = block[i].astype(np.float64)
            norm = fit.var(axis=(0,1)).sum()
            return ((q*q).sum(1)[:,None]+(ref*ref).sum(1)[None,:]-2*(q@ref.T))/max(norm,1e-8)
        b,p = costs(base),costs(position)
        def log_rank(d):
            true = np.diag(d)[:,None]
            rank = 1+(d<true).sum(1)+.5*((d==true).sum(1)-1)
            return np.log2(rank)
        ranks.append(log_rank(b)-log_rank(b+p))
    return np.mean(ranks,axis=0)


def layout(raw, tol):
    """Face anchors and pose nose relative to shoulder midpoint in units of shoulder width."""
    shoulders = raw["pose_xyz"][:,:,[11,12],:2]
    width = torch.linalg.vector_norm(shoulders[:,:,0]-shoulders[:,:,1],dim=-1)
    ok = raw["time_mask"] & raw["pose_mask"][:,:,[11,12]].all(-1) & (width>tol)
    neck = shoulders.mean(2)
    points = torch.cat((raw["face_xy"],raw["pose_xyz"][:,:,0:1,:2]),2)
    valid = torch.cat((raw["face_mask"],raw["pose_mask"][:,:,0:1]),2)&ok[...,None]
    z = (points-neck[:,:,None,:])/width.clamp_min(tol)[...,None,None]
    z = torch.where(valid[...,None],z,torch.nan)
    return torch.nanmedian(z,dim=1).values.numpy(),width,valid


def anchor_offsets(geometry, owners, train, val, groups):
    """Cross-fit each unknown signer's calibration on the 160 other vocabulary items."""
    train_ids = np.unique(owners[train])
    assert set(train_ids).isdisjoint(owners[val])
    ref = np.median([np.nanmedian(geometry[train[owners[train]==p]],axis=0)
                     for p in train_ids],axis=0)
    delta = np.zeros_like(geometry[val])
    for who in np.unique(owners[val]):
        part = owners[val]==who
        for g in np.unique(groups):
            use = part & (groups!=g)
            delta[part & (groups==g)] = ref-np.nanmedian(geometry[val[use]],axis=0)
    assert np.isfinite(delta).all()
    return delta


def apply_offsets(raw, width, valid, delta, sign):
    out = dict(raw)
    shift = sign*torch.as_tensor(delta)[:,None,:,:]*width[...,None,None]
    shift = torch.where(valid[...,None],shift,0.)
    out["face_xy"] = raw["face_xy"]+shift[:,:,:-1]
    out["pose_xyz"] = raw["pose_xyz"].clone()
    out["pose_xyz"][:,:,0,:2] += shift[:,:,-1]
    return out

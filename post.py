"""Stores everything the figures need from trained models: python post.py [DATASET ...]

outputs/models/post_{dataset}.pkl holds, for seed 0, regional errors and scales of every method,
coverage against the number of merged owners, owner-level covariances and the KnowAir case study."""
import gc
import os
import pickle
import sys

import gpu
gpu.cap()
import numpy as np
import torch

import fusion as fu
import run_all as ra
from data import DATASETS, Panel
from paths import MOD
from suites import BACKBONES, LOCAL, selected


@torch.no_grad()
def by_scale(P, own):
    om, ov, oy, on = own
    r = {}
    for s, B in fu.merged(P).items():
        v = torch.einsum("bk,thkj,bj->thb", B, ov, B).clamp(min=1e-12).sqrt()
        ok = on @ B.T > 0.5 * (B @ P.n_k)
        r[s] = (((((oy - om) @ B.T).abs() <= fu.Q90 * v) & ok).float().sum((0, 1)) / ok.float().sum((0, 1))).cpu().numpy()
    return r


@torch.no_grad()
def owner_corr(own, h=11):
    """Correlation of the owners' total errors at one horizon over the test period.

    Stated: the covariance is computed for every origin from what is known at that origin and from the sensors that
    report at the target time, then averaged. Realized: second moments of the corrected errors at the same origins."""
    om, ov, oy, on = own
    ok = (on[:, h] > 0).all(-1)
    e = (oy - om)[ok, h].double()
    corr = lambda C: (C / C.diagonal().sqrt()[:, None] / C.diagonal().sqrt()).cpu().numpy()
    return corr((e - e.mean(0)).T @ (e - e.mean(0)) / len(e)), corr(ov[ok, h].double().mean(0)), int(ok.sum())


def case_knowair(P, d, law, own):
    """Maps at horizon 8 and the regional series at horizon 6, both indexed by the TARGET time tau."""
    org = d["org"].cpu().numpy()
    t2 = {int(t): i for i, t in enumerate(org)}
    y = P.d["y"].mean(1)                                                   # KnowAir has no missing readings
    targets = np.arange(org[0] + 12, org[-1] + 1)
    tau = int(targets[np.argmax(y[targets])])
    mu, var = fu.marginals(P, d, law)
    h, hs = 8, 6
    i = t2[tau - h]
    assert org[i] + h == tau and np.allclose((d["Y"][i, :, h - 1] * P.sd + P.mu).cpu().numpy(), P.d["y"][tau], atol=1e-2)
    win = np.arange(tau - 110, min(tau + 70, targets[-1] + 1))
    j = np.array([t2[int(t) - hs] for t in win])
    assert (org[j] + hs == win).all()
    om, ov, oy, on = own
    m0 = float(P.mu.mean())
    mean = (om[j, hs - 1].sum(-1) / P.N).cpu().numpy() + m0
    obs = (oy[j, hs - 1].sum(-1) / P.N).cpu().numpy() + m0
    assert np.allclose(obs, y[win], atol=1e-2)
    return dict(tau=tau, h=h, origin=int(org[i]), obs=P.d["y"][tau].copy(), mean=(mu[i, :, h - 1] * P.sd + P.mu).cpu().numpy(),
                win=win, hs=hs, s_obs=obs, s_mean=mean, s_sd=(ov[j, hs - 1].sum((-1, -2)).sqrt() / P.N).cpu().numpy(), peak_mean=float(y[tau]))


def main(name):
    P = Panel(name)
    sel = selected(name, 0)
    out = dict(groups=P.groups, coords=P.d["coords"], selected=sel, methods={}, fp=ra.fingerprint())
    for b in BACKBONES:
        parts, d, info = ra.prepare(P, b, 0, "test", raw=b == "FedAvg")
        kinds = [("block", b, None)] + ([("fhf", "FHF", None)] if b == "FedAvg" else [])
        if b == sel:
            kinds += [("chime", LOCAL, dict(m=0)), ("chime", "FedCHIME", {})]
        for kind, tag, cfg in kinds:
            gpu.guard()
            law, extra = ra.make_law(P, parts, d, kind, cfg)
            o, _, r = fu.metrics(P, d, law, detail=True)
            own = r["own"]
            rec = dict(metrics=o, rcov_h=r["rcov_h"], scale=by_scale(P, own), z=(r["re"] / r["rs"])[r["ok"]][::7])
            rec["z6"] = (r["re"] / r["rs"])[:, 5][r["ok"][:, 5]]
            if tag == "FedCHIME":
                rec["corr"], rec["vol"], rec["v"] = owner_corr(own), extra["vol"], law["v"].cpu().numpy()
            if name == "KnowAir" and tag in (sel, "FedCHIME"):
                rec["case"] = case_knowair(P, d, law, own)
            out["methods"][tag] = rec
            print(name, tag, round(o["R_PICP"], 3), {k: round(float(np.mean(v)), 3) for k, v in rec["scale"].items()}, flush=True)
            del law, own, r
        del parts, d
        gc.collect(), torch.cuda.empty_cache()
    pickle.dump(out, open(os.path.join(MOD, f"post_{name}.pkl"), "wb"))


if __name__ == "__main__":
    for n in sys.argv[1:] or DATASETS:
        main(n)
        gc.collect(), torch.cuda.empty_cache()

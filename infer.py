"""Paired moving-block bootstrap over test origins (GPU). python infer.py -> outputs/models/bootstrap.json

For every network, two laws are compared on identical origins. Horizons and sensors are first averaged within an
origin; blocks of consecutive origins are then resampled jointly for all seeds and both laws (circular blocks), so an
interval describes the uncertainty of the finite test record for the trained networks at hand. The variation over
training runs is reported separately as the standard deviation and the number of wins over seeds. Seeds are not
treated as independent records, and nothing is pooled over networks."""
import json
import os

import gpu
gpu.cap()
import numpy as np
import torch

from data import META
from paths import MOD, SERIES
from plots import BASE, DS, rows
from rescore import es_valid
from suites import LOCAL, selected

DEV, B, DAYS = "cuda", 4000, (1, 3, 7)
NUM = {"CRPS": ("c", "n"), "R_CRPS": ("rc", "rn"), "ES": ("es", None)}


def load(r):
    z = np.load(os.path.join(SERIES, r["series"] + ".npz"))
    assert str(z["fp"]) == r["fp"]
    return z


def compare(ds, a, b, metric):
    """Reduction (%) of the score of a against b; a and b are lists of series, one per seed."""
    n, m = NUM[metric]
    f = lambda L, k: torch.stack([torch.as_tensor(z[k], device=DEV).double() for z in L])
    na, nb = f(a, n), f(b, n)
    da, db = (f(a, m), f(b, m)) if m else [torch.as_tensor(es_valid(ds)[1], device=DEV).double().expand_as(na)] * 2
    org = a[0]["es_org" if metric == "ES" else "org"]
    assert all(np.array_equal(org, z["es_org" if metric == "ES" else "org"]) for z in a + b)
    T = na.shape[1]
    if T < 2:
        raise ValueError(f"{ds} {metric}: at least two test origins are required")
    step = float(np.median(np.diff(org)))
    longest = max(1, round(max(DAYS) * META[ds]["spd"] / step))
    if longest > T:
        raise ValueError(
            f"{ds} {metric}: the {max(DAYS)}-day bootstrap needs a block of {longest} origins, "
            f"but only {T} are available. Use the full test period or choose shorter blocks in DAYS."
        )
    red = lambda q: 100 * (1 - (q[0] / q[1]) / (q[2] / q[3]))
    X = torch.stack([na, da, nb, db])                                                      # 4, seeds, T
    point = red(X.sum(-1))
    out = dict(mean=float(point.mean()), seeds=point.tolist(), sd=float(point.std()), wins=int((point > 0).sum()),
               diff=float(((X[2].sum(-1) / X[3].sum(-1)) - (X[0].sum(-1) / X[1].sum(-1))).mean()))
    cs = torch.cat([torch.zeros_like(X[..., :1]), torch.cat([X, X], -1).cumsum(-1)], -1)
    g = torch.Generator(device=DEV).manual_seed(0)
    for d in DAYS:
        L = max(1, round(d * META[ds]["spd"] / step))
        k = max(1, round(T / L))
        i = torch.randint(T, (B, k), device=DEV, generator=g)
        s = torch.zeros(*X.shape[:2], B, device=DEV, dtype=torch.float64)
        for j in range(k):
            s += cs[..., i[:, j] + L] - cs[..., i[:, j]]
        q = red(s).mean(0)
        out[f"ci{d}"] = [float(v) for v in torch.quantile(q, torch.tensor([0.025, 0.975], device=DEV, dtype=torch.float64))]
        out[f"blocks{d}"] = k
    return out


def main():
    M = {(r["dataset"], r["method"], r["seed"]): r for r in rows("main")}
    S = {(r["dataset"], r["variant"], r["method"], r["seed"]): r for r in rows("same")}
    res = []
    for ds in DS:
        for v in ("fixed", "selected"):
            ours = [load(S[(ds, v, "FedCHIME", s)]) for s in range(5)]
            for o in ("owner-independent", LOCAL, "local + regional scale", "local + common correlation", "MinT (raw)", "FedCHIME (raw)"):
                other = [load(S[(ds, v, o, s)]) for s in range(5)]
                for m in NUM:
                    if m != "ES" or o != "local + common correlation":
                        res.append(dict(dataset=ds, group=v, a="FedCHIME", b=o, metric=m, **compare(ds, ours, other, m)))
        for b in [x for x in BASE if x != "FHF"]:
            plus = [load(M[(ds, b + "+", s)]) for s in range(5)]
            for o in (b, b + "|local"):
                other = [load(M[(ds, o, s)]) for s in range(5)]
                for m in NUM:
                    res.append(dict(dataset=ds, group="backbone", a=b + "+", b=o, metric=m, **compare(ds, plus, other, m)))
        ours = [load(M[(ds, selected(ds, s) + "+", s)]) for s in range(5)]
        for b in BASE:
            other = [load(M[(ds, b, s)]) for s in range(5)]
            for m in NUM:
                res.append(dict(dataset=ds, group="methods", a="FedCHIME", b=b, metric=m, **compare(ds, ours, other, m)))
        print(ds, len(res), flush=True)
    json.dump(res, open(os.path.join(MOD, "bootstrap.json"), "w"))


if __name__ == "__main__":
    main()

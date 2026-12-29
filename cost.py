"""Timing of the fusion layer without scoring; run alone on the GPU. python cost.py -> outputs/models/cost.json

residuals  evaluation of the trained backbone on training + validation origins
fit        complete fit of the layer for all 16 owners (both sketches, noise floor, scales, gains)
origin     one online step for one origin: owners' vectors, factor, corrected means (the owners are simulated in sequence)
region     mean and variance of the regional total for one origin and all horizons"""
import json
import os
import time

import gpu
gpu.cap(1)
import numpy as np
import torch

import fusion as fu
import run_all as ra
from data import DATASETS, Panel
from paths import MOD
from suites import selected

out = {}


def clock(f, n):
    v = []
    for i in range(n + 5):
        torch.cuda.synchronize()
        t = time.perf_counter()
        f(i)
        torch.cuda.synchronize()
        v.append(time.perf_counter() - t)
    return float(np.median(v[5:]))


for ds in DATASETS:
    P = Panel(ds)
    parts, te, info = ra.prepare(P, selected(ds, 0), 0, "test")
    fit = []
    for _ in range(3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        ch = fu.Chime(P, dict(fu.CFG)).fit(parts)
        torch.cuda.synchronize()
        fit.append(time.perf_counter() - t)
    one = lambda i: {k: v[i:i + 1] for k, v in te.items()}

    def step(i):
        d = one(i)
        f = ch.online(d["A"])
        for u, g in zip(ch.fs, ch.g):
            u.local_mean(fu.flat(d["A"], g), f)
    law = ch.law(te)
    sub = lambda i: {**law, "m": law["m"][i:i + 1], "s": law["s"][i:i + 1], "v": law["v"][i:i + 1]}
    out[ds] = dict(residual_s=info["resid_s"], fit_s=float(np.median(fit)), origin_ms=1e3 * clock(step, 200),
                   region_ms=1e3 * clock(lambda i: fu.owner_law(P, one(i), sub(i)), 200), rank=ch.info["rank"])
    print(ds, out[ds], flush=True)
    del parts, te, law, ch
    torch.cuda.empty_cache()
json.dump(out, open(os.path.join(MOD, "cost.json"), "w"), indent=1)

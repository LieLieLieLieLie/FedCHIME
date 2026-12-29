"""Monte Carlo error of the energy score: ten repetitions of its random draws, seed 0, selected backbone.
python mc_error.py -> outputs/models/mc_error.json"""
import json
import os

import gpu
gpu.cap()
import numpy as np
import torch

import fusion as fu
import run_all as ra
from data import DATASETS, Panel
from paths import MOD
from suites import selected

out = {}
for ds in DATASETS:
    P = Panel(ds)
    parts, te, _ = ra.prepare(P, selected(ds, 0), 0, "test")
    es = {}
    for tag, kind, cfg in (("backbone", "block", {}), ("FedCHIME", "chime", {})):
        law, _ = ra.make_law(P, parts, te, kind, cfg)
        es[tag] = [fu.metrics(P, te, law, es_seed=s)[0]["ES"] for s in range(10)]
        del law
        torch.cuda.empty_cache()
    a, b = np.array(es["FedCHIME"]), np.array(es["backbone"])
    out[ds] = dict(es, rel_sd=float(100 * a.std(ddof=1) / a.mean()), red_mean=float((100 * (1 - a / b)).mean()), red_sd=float((100 * (1 - a / b)).std(ddof=1)))
    print(ds, {k: v for k, v in out[ds].items() if not isinstance(v, list)}, flush=True)
    del parts, te
    torch.cuda.empty_cache()
json.dump(out, open(os.path.join(MOD, "mc_error.json"), "w"), indent=1)

"""Job lists of all experiment suites.

Every job names a trained backbone and the joint law that is attached to it, so all
suites except `scale` reuse the checkpoints of the main comparison."""
import functools
import os

import torch

from paths import CKPT

BACKBONES = ["FedAvg", "FedGTP", "FUELS", "MPFedAvg", "FedSTGD", "AutoFed", "FedDis", "SC-FSGL", "Atlas"]
EVENT = {"KnowAir": (75.0, 1, 0.30), "METR-LA": (45.0, -1, 0.20), "PEMS-BAY": (50.0, -1, 0.08)}   # threshold, side, share of sensors


def ckpt(ds, tag, b, seed):
    return os.path.join(CKPT, f"{ds}_{tag}_{b}_r100_s{seed}.pth")


@functools.lru_cache(None)
def losses(ds, seed):
    return {b: torch.load(ckpt(ds, "geo16", b, seed), map_location="cpu")["info"]["val"] for b in BACKBONES}


def selected(ds, seed):
    """Backbone with the lowest validation loss among all trained backbones of this run."""
    val = losses(ds, seed)
    return min(val, key=val.get)


LOCAL = "local"                 # innovation correction and calibration of every owner alone (no sketch)
ABLATION = {
    "Full": {},
    "w/o synchronization": dict(sync=False),
    "w/o common shocks": dict(m=0),
    "w/o joint coupling": dict(joint=False),
    "w/o innovation gain": dict(gain=False),
    "w/o evidence noise floor": dict(rho=0.0),
    "w/o weight shrinkage": dict(shrink=False),
    "w/o spectral cutoff": dict(shrink=False, test=False),
    "diagonal private law": dict(block=False),
    "static common scale": dict(scale="static"),
    "unit common scale": dict(scale="unit"),
    "in-sample calibration": dict(cal="reuse"),
}
SWEEP = {
    "m": [64, 128, 256, 512, 1024, 2048, 4096, 8192, None],
    "noise": [0.0, 0.25, 0.5, 1.0, 2.0, 4.0],
    "miss": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
    "shift": [0.0, 0.125, 0.25, 0.5, 0.75],
    "part": [0.0, 0.25, 0.5, 0.75, 1.0],
    "energy": [0.5, 0.6, 0.7, 0.8, 0.9],
    "rmax": [1, 2, 4, 8, 16, 32, 48, 64],
    "rho": [0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0],
    "ridge": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1],
    "edge": [1.0, 1.25, 1.5, 2.0, 3.0],
}
DEFAULT = dict(m=4096, noise=0.0, miss=0.0, shift=0.0, part=1.0, energy=0.8, rmax=48, rho="auto", ridge=1e-2, edge=1.0)
# rules on identical forecasts: name -> (law, configuration)
RULES = {
    "sensor-independent": ("diag", {}),
    "owner-independent": ("block", {}),
    "intersection bound": ("como", {}),
    LOCAL: ("chime", dict(m=0)),
    "local + regional scale": ("chime", dict(m=0, ctrl="scale")),
    "local + common correlation": ("chime", dict(m=0, ctrl="equi")),
    "MinT (raw)": ("fhf", {}),
    "FedCHIME (raw)": ("chime", dict(m=None)),
    "FedCHIME": ("chime", {}),
}


def job(suite, ev, ds, method, seed, law, variant="", backbone=None, K=16, mode="geo", **cfg):
    return dict(suite=suite, eval=ev, dataset=ds, method=method, variant=variant, K=K, mode=mode, seed=seed,
                law=law, backbone=backbone or selected(ds, seed), cfg=cfg)


def jobs(a):
    out = []
    for s in a.seeds:
        for ds in a.datasets:
            mk = lambda *x, **k: out.append(job(a.suite, a.eval, ds, *x, **k))
            if a.suite == "main":               # every backbone alone, with local correction, and with the fusion layer
                for b in BACKBONES:
                    mk(b, s, "block", backbone=b)
                    mk(b + "|local", s, "chime", backbone=b, m=0)
                    mk(b + "+", s, "chime", backbone=b)
                mk("FHF", s, "fhf", backbone="FedAvg")
            if a.suite == "same":               # identical forecasts on FedAvg and on the validation-selected backbone
                for v, b in (("fixed", "FedAvg"), ("selected", selected(ds, s))):
                    for n, (law, c) in RULES.items():
                        mk(n, s, law, v, backbone=b, **c)
            if a.suite == "ablation":
                for v, c in ABLATION.items():
                    mk("FedCHIME", s, "chime", v, **c)
            if a.suite == "sweep":
                for k, vals in SWEEP.items():
                    for v in vals:
                        mk("FedCHIME", s, "chime", f"{k}={v}", **{k: v})
            if a.suite == "events" and ds in EVENT:
                for b in BACKBONES:
                    mk(b, s, "block", backbone=b)
                mk("FHF", s, "fhf", backbone="FedAvg")
                for n in ("owner-independent", LOCAL, "local + regional scale", "MinT (raw)", "FedCHIME"):
                    mk(n, s, RULES[n][0], "selected", **RULES[n][1])
            if a.suite == "scale":              # number of owners and how sensors are assigned
                for K, mode in [(4, "geo"), (8, "geo"), (16, "geo"), (32, "geo"), (16, "random")]:
                    mk("backbone", s, "block", K=K, mode=mode)
                    mk("FedCHIME", s, "chime", K=K, mode=mode)
    return out

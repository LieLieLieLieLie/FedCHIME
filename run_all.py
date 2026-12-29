"""Resumable experiment runner. Every finished run is one JSON line in outputs/models.

python run_all.py --suite main --eval test --seeds 0 1 2 3 4 --shard 0/2

A line carries the fingerprint of the evaluation code and configuration and the hash of the checkpoint
it was computed from. The runner does not add to records of another code version, and the table scripts
refuse suites in which fingerprints are mixed or keys occur twice.
"""
import argparse
import ast
import gc
import glob
import hashlib
import json
import os
import time

import gpu

gpu.cap()
import numpy as np
import torch

import data
import fhf
import fl
import fusion as fu
import suites
from data import DATASETS, Panel
from paths import HERE, MOD, RES, SERIES
from suites import EVENT

KEY = ("suite", "eval", "dataset", "method", "variant", "K", "mode", "seed")
MB = 4 / 2 ** 20               # MiB of one FP32 number


def sha(path, n=12):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:n]


def syntax(path):
    """Syntax tree of a source file without its documentation strings; comments and line ends do not matter."""
    tree = ast.parse(open(path, encoding="utf8").read())
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(n, clean=False) is not None:
            n.body = n.body[1:]
    return ast.dump(tree)


def fingerprint():
    h = hashlib.sha256()
    for f in ("data.py", "fl.py", "chime.py", "fusion.py", "fhf.py"):
        h.update(syntax(os.path.join(HERE, f)).encode())
    h.update(json.dumps([fu.CFG, fu.RHO, data.META], sort_keys=True).encode())
    return h.hexdigest()[:12]


def key(r):
    return json.dumps([r[k] for k in KEY])


def done(suite, ev, fp):
    """Keys of the finished runs of a suite."""
    r = [json.loads(l) for f in glob.glob(os.path.join(MOD, f"{suite}_{ev}_[0-9].jsonl")) for l in open(f, encoding="utf8")]
    if any(x["fp"] != fp for x in r):
        raise SystemExit(f"{RES} holds records of another code version; set CHIME_RESULTS to a new folder")
    return {key(x) for x in r}


def state(P, method, seed, tag):
    """Trained parameters are cached so that figures and later suites never retrain."""
    f = suites.ckpt(P.name, tag, method, seed)
    if not os.path.exists(f):
        net, info = fl.train(P, method, seed=seed, rounds=100)
        torch.save(dict(sd=net.state_dict(), info=info, norm=net.norm), f + ".tmp")
        os.replace(f + ".tmp", f)
    z = torch.load(f, map_location="cuda")
    net = fl.Model(P, method, norm=z.get("norm")).to("cuda")
    net.load_state_dict(z["sd"])
    return net.eval(), {**z["info"], "ckpt": f"{os.path.basename(f)}:{sha(f)}"}


def prepare(P, method, seed, ev, tag="geo16", raw=False):
    """Trained backbone -> residual dictionaries of the fitting periods and of the scored period.

    ev="test": laws are fitted on train + validation and scored on the test period.
    ev="val" : laws are fitted on train + first half of validation, scored on its second half."""
    net, info = state(P, method, seed, tag)
    torch.cuda.synchronize()
    t0 = time.time()
    tr = fu.residuals(P, fl.predict(P, net, "train"), slim=not raw, half=True)
    torch.cuda.empty_cache()
    va = fu.residuals(P, fl.predict(P, net, "val"))
    if ev == "test":
        res = [tr, va], fu.residuals(P, fl.predict(P, net, "test"))
    else:
        n = len(va["org"]) // 2
        res = [tr, {k: v[:n - 2 * P.H] for k, v in va.items()}], {k: v[n:] for k, v in va.items()}
    torch.cuda.synchronize()
    info["resid_s"] = time.time() - t0
    return res[0], res[1], info


def make_law(P, parts, d, kind, cfg=None, cache=None):
    torch.cuda.synchronize()
    t0, extra = time.time(), {}
    if kind == "chime":
        law, ch = fu.chime_law(P, parts, d, cfg, cache)
        extra = {k: ch.info.get(k) for k in ("rank", "r1", "rho", "vol", "own_scale", "ctrl", "D", "D1", "T", "T1", "Tv", "Te", "thr", "g", "eig0")}
        extra["m"] = {**fu.CFG, **(cfg or {})}["m"]
    elif kind == "fhf":
        law = fhf.law(P, parts, d)
        extra = dict(raw_MiB=sum(len(p["org"]) for p in parts) * P.N / P.K * P.H * MB)
    else:
        law = fu.block_law(P, parts, d, diag=kind == "diag")
        law["como"] = kind == "como"
    torch.cuda.synchronize()
    return law, dict(extra, law_s=time.time() - t0)


@torch.no_grad()
def events(P, d, law, S=200, n=1500):
    """P(at least a given share of the sensors is beyond the threshold), horizons 3 and 12, with naive references.

    Targets without any reading enter the scores returned here as a perfect forecast (0, 0). rescore.py removes them from
    the stored series, and every table uses its values."""
    thr, side, share = EVENT[P.name]
    gen = torch.Generator(device="cuda").manual_seed(3)
    idx = torch.linspace(0, len(d["org"]) - 1, n, device="cuda").long()
    hs = [2, 11]
    f = lambda v, mm: (((v - thr) * side > 0) * mm).sum(-2) / mm.sum(-2).clamp(min=1) >= share
    p, o = [], []
    for j in idx.split(25):
        x = fu.sample(P, d, law, j, S, gen)[..., hs] * P.sd[None, None, :, None] + P.mu[None, None, :, None]
        y = d["Y"][j][..., hs] * P.sd[None, :, None] + P.mu[None, :, None]
        m = d["M"][j][..., hs].float()
        p.append(f(x, m[:, None]).float().mean(1)), o.append(f(y, m).float())
    p, o = torch.cat(p), torch.cat(o)
    e = f(P.y[:P.t1, :, None], P.m[:P.t1, :, None].float())[:, 0].float()                         # event series of the training period
    rate = e.mean()
    tod = torch.stack([e[P.tod[:P.t1] == k].mean() for k in range(P.spd)])
    ref = tod[P.tod[d["org"][idx][:, None] + torch.tensor(hs, device="cuda") + 1]]
    b = lambda q: float(((q - o) ** 2).mean())
    return dict(BS=b(p), BS3=float(((p - o) ** 2)[:, 0].mean()), BS12=float(((p - o) ** 2)[:, 1].mean()), BS_rate=b(rate), BS_tod=b(ref),
                base=float(o.mean()), base_train=float(rate)), dict(org=d["org"][idx].cpu().numpy(), p=p.cpu().numpy(), o=o.cpu().numpy())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--suite", default="main")
    a.add_argument("--eval", default="test", choices=["val", "test"])
    a.add_argument("--seeds", type=int, nargs="+", default=[0])
    a.add_argument("--datasets", nargs="+", default=DATASETS)
    a.add_argument("--shard", default="0/1")
    a = a.parse_args()
    i, n = map(int, a.shard.split("/"))
    fp = fingerprint()
    assert 0 <= i < n <= 10
    path = os.path.join(MOD, f"{a.suite}_{a.eval}_{i}.jsonl")
    every, seen = suites.jobs(a), done(a.suite, a.eval, fp)
    unit = lambda r: (r["seed"], r["dataset"], r["K"], r["mode"], r["backbone"])
    units = sorted({unit(r) for r in every})[i::n]                  # one backbone per unit; a shard does not depend on what is finished
    jobs = [r for u in units for r in every if unit(r) == u and key(r) not in seen]
    print(f"{len(jobs)} runs, fingerprint {fp}", flush=True)
    P = tag = pre = res = cache = None
    for r in jobs:
        t = f"{r['mode']}{r['K']}"
        if tag != (r["dataset"], t, r["seed"]):
            P = pre = res = cache = None
            gc.collect(), torch.cuda.empty_cache()
            P, tag = Panel(r["dataset"], K=r["K"], mode=r["mode"], seed=r["seed"]), (r["dataset"], t, r["seed"])
        if pre != r["backbone"]:
            res = cache = None
            gc.collect(), torch.cuda.empty_cache()
            raw = any(x["law"] == "fhf" and unit(x) == unit(r) for x in jobs)
            res, pre, cache = prepare(P, r["backbone"], r["seed"], a.eval, t, raw), r["backbone"], {}
        gpu.guard()
        law, extra = make_law(P, res[0], res[1], r["law"], r["cfg"], cache)
        info = res[2]
        out, ser, _ = (*events(P, res[1], law), None) if a.suite == "events" else fu.metrics(P, res[1], law, rich=a.suite == "same")
        rec = {**r, **out, **extra, "fp": fp, "ckpt": info["ckpt"], "val": info["val"], "resid_s": info["resid_s"],
               "train_s": info["train_s"], "train_MiB": info["up_MB"], "params": info["params"]}
        if a.suite in ("main", "same", "events"):
            name = "_".join(str(r[k]) for k in ("suite", "dataset", "method", "variant", "seed")).replace("|", "-").replace("/", "-").replace(" ", "")
            # Keep published test filenames stable when validation is run afterwards.
            if a.eval != "test":
                name = f"{a.eval}_{name}"
            np.savez_compressed(os.path.join(SERIES, name + ".npz"), fp=fp, **ser)
            rec["series"] = name
        with open(path, "a", encoding="utf8") as f:
            f.write(json.dumps(rec) + "\n")
        print(r["dataset"], r["method"], r["variant"], r["seed"], " ".join(f"{k} {out[k]:.4f}" for k in ("CRPS", "ES", "R_CRPS", "R_PICP", "BS") if k in out),
              f"{extra['law_s']:.1f}s", flush=True)
        del law
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

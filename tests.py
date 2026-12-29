"""Acceptance tests (GPU). python tests.py  ->  outputs/tests.json

Tests 4 to 6 need neither data nor trained networks (python tests.py quick). The others need the 225 networks that stage 0
of pipeline.py trains; without them they are reported as skipped, nothing is trained here.

1 causality     a forecast does not depend on the other origins of its batch (nine backbones)
2 prefix        the fusion layer at origin t is unchanged when later origins are removed
3 marginals     removing the joint coupling leaves every sensor-level quantity unchanged
4 conditioning  the additive protocol equals direct conditioning of the joint Gaussian (r = 0, rho > 0, unequal owners)
5 sketch        multipliers depend on key and stamp only; entry error m^-1/2; planted shocks are found
6 reconciliation MinT equals an independently written projection form of the published estimator
7 reuse         the validation losses stored with the checkpoints are reproduced"""
import json
import math
import os
import sys

import gpu
gpu.cap()
import torch

import chime
import data
import fhf
import fl
import fusion as fu
import run_all as ra
import suites
from paths import RES

DEV, DT = "cuda", torch.float64
out = {}


def ok(name, value, limit):
    out[name] = dict(value=value, limit=limit, passed=bool(value <= limit))
    print(("ok   " if value <= limit else "FAIL ") + f"{name}: {value:.3g} (limit {limit:g})", flush=True)


@torch.no_grad()
def causality(ds, seed):
    P = data.Panel(ds, seed=seed)
    for b in suites.BACKBONES:
        net, _ = ra.state(P, b, seed, "geo16")
        a = P.origins("test")[256:512]
        f = lambda t: [q[:, 0][P.on] for q in net(*(lambda x: (x[0], x[3], x[4]))(P.batch(t)))[:2]]
        full, same, single = f(a), f(a[:1].expand(256)), f(a[:1])
        far = f(torch.cat([a[:1], P.origins("test")[-255:]]))
        for tag, z in (("replaced", same), ("future", far), ("single", single)):
            d = max(float((x - y).abs().max()) for x, y in zip(full, z))
            ok(f"causality/{ds}/{b}/{tag}", d, 1e-6 if tag != "single" else 2e-4)


@torch.no_grad()
def layer(ds, seed):
    P = data.Panel(ds, seed=seed)
    parts, te, _ = ra.prepare(P, suites.selected(ds, seed), seed, "test")
    cache = {}
    law, ch = fu.chime_law(P, parts, te, {}, cache)
    cut = {k: v[:700] for k, v in te.items()}
    for name, cfg in (("Full", {}), ("w/o joint coupling", dict(joint=False)), ("static common scale", dict(scale="static"))):
        a, c = fu.chime_law(P, parts, te, cfg, cache)
        b = c.law(cut)
        ok(f"prefix/{ds}/{name}", max(float((a["m"][:700] - b["m"]).abs().max()), float((a["v"][:700] - b["v"]).abs().max())), 1e-4)
        if name == "w/o joint coupling":
            (m0, v0), (m1, v1) = fu.marginals(P, te, law), fu.marginals(P, te, a)
            ok(f"marginals/{ds}/mean", float((m0 - m1).abs().max()), 1e-5)
            ok(f"marginals/{ds}/variance", float((v0 / v1 - 1).abs().max()), 1e-5)
            x, y = fu.metrics(P, te, law)[0], fu.metrics(P, te, a)[0]
            ok(f"marginals/{ds}/MAE,RMSE,CRPS", max(abs(x[k] / y[k] - 1) for k in ("MAE", "RMSE", "CRPS")), 1e-6)
            (_, c0), (_, c1) = fu.owner_law(P, te, law), fu.owner_law(P, te, a)
            q0, q1 = c0.diagonal(dim1=-2, dim2=-1), c1.diagonal(dim1=-2, dim2=-1)
            ok(f"marginals/{ds}/owners without a valid sensor", int(((q0 == 0) != (q1 == 0)).sum()), 0)      # their totals are 0 in both laws
            ok(f"marginals/{ds}/within-owner variance", float((q0[q1 > 0] / q1[q1 > 0] - 1).abs().max()), 1e-4)
            # joint sampling reproduces the stated regional variance of both laws
            g = torch.Generator(device=DEV).manual_seed(1)
            for tag, l, c_ in (("joint", law, c0), ("split", a, c1)):
                i = torch.arange(0, 2000, 250, device=DEV)
                s = torch.cat([fu.sample(P, te, l, i, 500, g) for _ in range(8)], 1)
                e = (s * (P.sd[None, :, None] * te["M"][i].float())[:, None]).sum(2)
                u, v = e.var(1), c_[i].sum((-1, -2))
                ok(f"sampling/{ds}/{tag} variance ratio", float((u[v > 0] / v[v > 0] - 1).abs().mean()), 0.04)


def conditioning():
    torch.manual_seed(0)
    for tag, r, rho in (("r=6,rho=0", 6, 0.0), ("r=6,rho=0.7", 6, 0.7), ("r=0,rho=0.7", 0, 0.7)):
        cl, L = [], []
        for n, p in ((7, 12), (3, 12), (15, 24), (1, 6)):
            q = 2 * p
            B = torch.randn(q, 2 * q, device=DEV, dtype=DT)
            c = chime.Client.__new__(chime.Client)
            c.S, c.pa, c.q, c.mean = B @ B.T / (2 * q) + 0.5 * torch.eye(q, device=DEV, dtype=DT), p, q, torch.randn(q, device=DEV, dtype=DT)
            cl.append(c)
            L.append(0.06 * torch.randn(q, r, device=DEV, dtype=DT) if r else torch.zeros(q, 1, device=DEV, dtype=DT))
        fs = []
        for c, l in zip(cl, L):
            f = chime.LocalFuser.__new__(chime.LocalFuser)
            f.set(c, l, rho)
            fs.append(f)
        A = [torch.randn(5, c.pa, device=DEV, dtype=DT) for c in cl]
        F = chime.Fusion(fs)
        f = F.factor(sum(x.message(a) for x, a in zip(fs, A)))
        mean = torch.cat([x.local_mean(a, f) for x, a in zip(fs, A)], 1)
        M = torch.cat([x.M for x in fs])
        cov = torch.block_diag(*[x.C for x in fs]) + M @ F.P @ M.T
        # direct: joint covariance of all (a, u), noisy record of a
        S = torch.block_diag(*[c.S - l @ l.T for c, l in zip(cl, L)]) + torch.cat(L) @ torch.cat(L).T
        ia, iu, o = [], [], 0
        for c in cl:
            ia += list(range(o, o + c.pa))
            iu += list(range(o + c.pa, o + c.q))
            o += c.q
        mu = torch.cat([c.mean for c in cl])
        Saa = S[ia][:, ia] + rho * torch.eye(len(ia), device=DEV, dtype=DT)
        G = torch.linalg.solve(Saa, S[ia][:, iu]).T
        ok(f"conditioning/{tag}/mean", float((mean - (mu[iu] + (torch.cat(A, 1) - mu[ia]) @ G.T)).abs().max()), 1e-10)
        ok(f"conditioning/{tag}/covariance", float((cov - (S[iu][:, iu] - G @ S[ia][:, iu])).abs().max()), 1e-10)


def sketch():
    torch.manual_seed(0)
    T, m, dims = 20000, 2048, [20, 60] * 8
    f = torch.randn(T, 5, device=DEV)
    X = [0.5 * f @ torch.randn(5, n, device=DEV) + torch.randn(T, n, device=DEV) for n in dims]
    X = [x @ torch.linalg.inv(torch.linalg.cholesky(x.T @ x / T)).T for x in X]
    t = torch.arange(T, device=DEV)
    w = chime.event_multipliers(t, m, 5, DEV)
    ok("sketch/multiplier mean", abs(float(w.mean())), 1e-3)
    ok("sketch/multiplier variance", abs(float(w.var()) - 1), 5e-3)
    p = torch.randperm(T, device=DEV)
    ok("sketch/order", float((chime.event_multipliers(t[p], 64, 5, DEV) - chime.event_multipliers(t, 64, 5, DEV)[p]).abs().max()), 0)
    S = chime.sketch_all(X, t, m, 5)
    Z = torch.cat(X, 1).double()
    C, G = Z.T @ Z / T, torch.cat(S).double()
    G = G @ G.T / m
    ok("sketch/entry error against m^-1/2", abs(float((G - C).pow(2).mean().sqrt()) * m ** 0.5 - 1), 0.05)
    g = lambda d: d * (1 / m + 1 / T)
    (L, a), (_, b) = chime.factorize(S, m, g), chime.factorize(S, m, g, shrink=False)
    ok("sketch/planted rank", abs(a["rank"] - 5), 0)
    ok("sketch/weights only", abs(a["rank"] - b["rank"]), 0)


@torch.no_grad()
def mint():
    """G = J - J W U (U' W U)^-1 U' with S = [I; C], U' = [-C, I] (Wickramasuriya et al., 2019, Theorem 1)."""
    torch.manual_seed(0)
    n, k = 30, 5
    C = torch.zeros(k, n, device=DEV, dtype=DT)
    C[torch.arange(n) % k, torch.arange(n)] = 1
    B = torch.randn(n + k, 80, device=DEV, dtype=DT)
    W = B @ B.T / 80
    S = torch.cat([torch.eye(n, device=DEV, dtype=DT), C])
    U = torch.cat([-C.T, torch.eye(k, device=DEV, dtype=DT)])
    J = torch.cat([torch.eye(n, device=DEV, dtype=DT), torch.zeros(n, k, device=DEV, dtype=DT)], 1)
    Wi = torch.linalg.inv(W)
    ok("reconciliation/projection form", float((torch.linalg.solve(S.T @ Wi @ S, S.T @ Wi) - (J - J @ W @ U @ torch.linalg.solve(U.T @ W @ U, U.T))).abs().max()), 1e-9)
    E = torch.randn(500, n, device=DEV, dtype=DT) @ torch.randn(n, n, device=DEV, dtype=DT)
    R, s, lam = fhf.shrink_cov(E)
    X = E / s
    num = den = 0.0                                   # Schaefer and Strimmer (2005), element by element
    for i in range(n):
        for j in range(n):
            if i != j:
                w = X[:, i] * X[:, j]
                num, den = num + float(((w - w.mean()) ** 2).mean() / len(X)), den + float(w.mean() ** 2)
    ok("reconciliation/shrinkage intensity", abs(lam - min(1, num / den)), 1e-9)


def reuse():
    worst = 0.0
    for ds in data.DATASETS:
        for s in range(5):
            P = data.Panel(ds, seed=s)
            vo = P.origins("val")
            vo = vo[torch.linspace(0, len(vo) - 1, 768, device=DEV).long()]
            for b in suites.BACKBONES:
                net, info = ra.state(P, b, s, "geo16")
                worst = max(worst, abs(fl.validate(P, net, vo) - info["val"]))
    ok("reuse/validation loss of 225 checkpoints", worst, 1e-5)


if __name__ == "__main__":
    conditioning(), sketch(), mint()
    nets = [suites.ckpt(d, "geo16", b, s) for d in data.DATASETS for b in suites.BACKBONES for s in range(5)]
    found = sum(map(os.path.exists, nets))
    if "quick" in sys.argv or found < len(nets):
        print(f"skipped: causality, prefix, marginals and reuse ({found} of {len(nets)} trained networks found)")
    else:
        for ds_, s_ in (("METR-LA", 2), ("PEMS-BAY", 0)):
            causality(ds_, s_)
        for ds_ in data.DATASETS:
            layer(ds_, 0)
        reuse()
    json.dump(out, open(os.path.join(RES, "tests.json"), "w"), indent=1)
    bad = [k for k, v in out.items() if not v["passed"]]
    print(len(out), "tests,", len(bad), "failed", bad)
    sys.exit(bool(bad))

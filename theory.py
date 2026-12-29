"""Numerical checks of the theoretical statements. Output: outputs/models/theory.pkl

phase     planted shocks of increasing strength, including none: eigenvalue, overlap, frequency above the cutoff
null      no shock at all under settings closer to the real scores: directions that pass the cutoff
spread    one shock of fixed strength carried by 16, 4, 2 or 1 owners: effect of the emptied diagonal blocks
shifted   real scores whose owners are rotated in time independently: surrogate null distribution per network
regional  variance of fixed regional totals under repeated independent sketches, raw and with exact diagonal blocks
recover   what a key holder and a party without the key can reconstruct"""
import math
import os
import pickle

import gpu
gpu.cap()
import numpy as np
import torch

import chime
import fusion as fu
import run_all as ra
from data import DATASETS, Panel
from paths import MOD
from suites import selected

DEV, DT = "cuda", torch.float64
FILE = os.path.join(MOD, "theory.pkl")
out = pickle.load(open(FILE, "rb")) if os.path.exists(FILE) else {}
K = 16


def save():
    pickle.dump(out, open(FILE, "wb"))


def top(sk, m, g, dims, rmax=48):
    """Eigenpairs of the off-diagonal sketch matrix and the number of directions above the cutoff."""
    S = torch.cat(sk).double()
    G = S @ S.T / m
    o = 0
    for d in dims:
        G[o:o + d, o:o + d] = 0
        o += d
    w, V = torch.linalg.eigh(G)
    return w, V, int((w > 2 * math.sqrt(g) + g).sum())


CONF = ((1024, 20000), (4096, 20000), (4096, 4000))


def phase():
    d, D, rows = 50, 800, []
    for m, T in CONF:
        g = D * (1 / m + 1 / T)
        for mult in (0.0, 0.3, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.6, 3.2, 4.0):
            for rep in range(200 if mult == 0 else 40):
                torch.manual_seed(100000 * rep + int(1000 * mult) + m + T)
                v = torch.randn(D, device=DEV)
                v /= v.norm()
                X = torch.randn(T, D, device=DEV)
                X = X + (X @ v)[:, None] * (math.sqrt(1 + mult * math.sqrt(g)) - 1) * v
                sk = chime.sketch_all(list(X.split(d, 1)), torch.arange(T, device=DEV), m, 11 + rep)
                w, V, r = top(sk, m, g, [d] * K)
                rows.append((m, T, g, mult, float(w[-1]), float((V[:, -1] @ v.double()) ** 2), r))
        print("phase", m, T, flush=True)
        gpu.guard()
    return rows


def ar(T, D, phi):
    """Gaussian AR(1) columns with unit variance, by FFT convolution."""
    n = 2 * T
    k = phi ** torch.arange(n, device=DEV, dtype=torch.float32)
    e = torch.randn(n, D, device=DEV)
    x = torch.fft.irfft(torch.fft.rfft(e, 2 * n, 0) * torch.fft.rfft(k, 2 * n)[:, None], 2 * n, 0)[T:n]
    return x * math.sqrt(1 - phi ** 2)


def null():
    rows = []
    for m, T in CONF + ((8192, 8192),):
        for tag in ("gaussian", "whitened", "truncated", "unequal", "autocorrelated"):
            for rep in range(100):
                torch.manual_seed(7 + 1000 * rep)
                dims = [50] * K if tag != "unequal" else [10, 20, 30, 40, 50, 60, 70, 120] * 2
                X = ar(T, sum(dims), 0.7) if tag == "autocorrelated" else torch.randn(T, sum(dims), device=DEV)
                Xs, Te = list(X.split(dims, 1)), T
                if tag != "gaussian":
                    cl = [chime.Client(x[:, : x.shape[1] // 2], x[:, x.shape[1] // 2:], 1e-2, 0.8 if tag == "truncated" else 1 - 1e-9) for x in Xs]
                    Xs = [c.scores(x) for c, x in zip(cl, Xs)]
                if tag == "autocorrelated":
                    Te = T / np.mean([fu.acf_energy(x, 24) for x in Xs])
                dims = [x.shape[1] for x in Xs]
                g = sum(dims) * (1 / m + 1 / Te)
                w, _, r = top(chime.sketch_all(Xs, torch.arange(T, device=DEV), m, 500 + rep), m, g, dims)
                rows.append((m, T, tag, r, float(w[-1]) / (2 * math.sqrt(g) + g)))
            q = [x for x in rows if x[:3] == (m, T, tag)]
            print("null", m, T, tag, sum(x[3] > 0 for x in q), len(q), np.mean([x[3] for x in q]), flush=True)
        gpu.guard()
    return rows


def spread():
    d, D, m, T, rows = 50, 800, 4096, 20000, []
    g = D * (1 / m + 1 / T)
    for n in (16, 4, 2, 1):
        for rep in range(40):
            torch.manual_seed(31 * rep + n)
            v = torch.zeros(D, device=DEV)
            v[: n * d] = torch.randn(n * d, device=DEV)
            v /= v.norm()
            X = torch.randn(T, D, device=DEV)
            X = X + (X @ v)[:, None] * (math.sqrt(1 + 3 * math.sqrt(g)) - 1) * v
            w, V, r = top(chime.sketch_all(list(X.split(d, 1)), torch.arange(T, device=DEV), m, 70 + rep), m, g, [d] * K)
            rows.append((n, r, float(w[-1]) / math.sqrt(g), float((V[:, -1] @ v.double()) ** 2)))
    return rows


def shifted(name, seed, B=40):
    """Rotations keep each owner's marginal law and autocorrelation; daily cycles may still align in part."""
    P = Panel(name, seed=seed)
    parts, _, _ = ra.prepare(P, selected(name, seed), seed, "test")
    ch = fu.Chime(P, dict(fu.CFG))
    org = torch.cat([p["org"] for p in parts])
    cls, Xs, infl = ch._clients(parts, 1)
    del parts
    torch.cuda.empty_cache()
    T, m = len(org), fu.CFG["m"]
    Te, dims = T / (sum(infl) / len(infl)), [c.d for c in cls]
    D = sum(dims)
    g = D * (1 / m + 1 / Te)
    w, _, r = top(chime.sketch_all(Xs, org, m, fu.CFG["key"]), m, g, dims)
    gen = torch.Generator().manual_seed(seed)
    nul = []
    for b in range(B):
        o = torch.randint(T // 20, T - T // 20, (P.K,), generator=gen).tolist()
        q, _, rr = top(chime.sketch_all([torch.roll(x, k, 0) for x, k in zip(Xs, o)], org, m, 9000 + b), m, g, dims)
        nul.append((rr, float(q[-1])))
    n95 = float(np.quantile([x[1] for x in nul], 0.95))
    rec = dict(dataset=name, seed=seed, D=D, T=T, Te=Te, g=g, thr=2 * math.sqrt(g) + g, above=r, rank=min(r, 48), top=float(w[-1]),
               null_freq=float(np.mean([x[0] > 0 for x in nul])), null_rank=float(np.mean([x[0] for x in nul])), n95=n95,
               above_n95=int((w > max(n95, 2 * math.sqrt(g) + g)).sum()))
    print(rec, flush=True)
    return rec, Xs, cls, org, P


def regional(name, Xs, cls, P, org, reps=200):
    """Fixed directions: the regional total at horizon 12 and one random direction."""
    Z = [x.double() - x.double().mean(0) for x in Xs]
    T, rows = len(org), []
    tot = [c.back[c.pa:].reshape(len(g), P.H, -1)[:, -1].T @ P.sd[torch.as_tensor(g, device=DEV)].double() for c, g in zip(cls, P.groups)]
    torch.manual_seed(5)
    rnd = [torch.randn(z.shape[1], device=DEV, dtype=DT) for z in Z]
    for tag, q in (("total", tot), ("random", rnd)):
        y = torch.stack([z @ a for z, a in zip(Z, q)], 1)                            # T x K projections; all a sketch of q needs
        Vk, V = (y ** 2).mean(0), (y.sum(1) ** 2).mean()
        ratio = float(Vk.sum() / V)
        for m in (64, 256, 1024, 4096):
            r = []
            for rep in range(reps):
                s = sum(y[i:i + 4096].T @ chime.event_multipliers(org[i:i + 4096], m, 40000 + rep, DEV).double() for i in range(0, T, 4096)) / math.sqrt(T)
                raw = (s.sum(0) ** 2).mean()
                r.append((float(raw / V), float((raw - (s ** 2).mean(1).sum() + Vk.sum()) / V)))
            r = np.array(r)
            rows.append((name, tag, m, ratio, r[:, 0].mean(), r[:, 0].std(ddof=1), r[:, 1].mean(), r[:, 1].std(ddof=1)))
            print(rows[-1], flush=True)
    return rows


def recover(name, x, org):
    rows, T = [], len(org)
    for m in (256, 1024, 2048, 4096):
        W = torch.cat([chime.event_multipliers(o, m, 5, DEV) for o in org.split(4096)]).double()
        s = (x.double().T @ W) / math.sqrt(T)
        xh = (W @ torch.linalg.solve(W.T @ W, s.T * math.sqrt(T))).T if m < T else x.double().T
        r2 = 1 - ((x.double().T - xh) ** 2).sum() / (x.double() ** 2).sum()
        del W, xh
        torch.cuda.empty_cache()
        y = torch.cat([chime.event_multipliers(o, m, 99, DEV).double() @ s.T for o in org.split(2048)])
        c = torch.nn.functional.cosine_similarity(y.T, x.double().T, dim=1).abs().mean()
        rows.append((name, m, T, m / T, float(r2), float(c)))
    print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    for k, f in (("phase", phase), ("null", null), ("spread", spread)):
        if k not in out:
            out[k] = f()
            save()
    for n in DATASETS:
        for s in range(5):
            if (n, s) in out.setdefault("shifted", {}):
                continue
            rec, Xs, cls, org, P = shifted(n, s)
            if s == 0:
                out.setdefault("regional", {})[n] = regional(n, Xs, cls, P, org)
                out.setdefault("recover", {})[n] = recover(n, Xs[0], org)
            out["shifted"][(n, s)] = rec
            save()
            del Xs, cls, P
            torch.cuda.empty_cache()
            gpu.guard()

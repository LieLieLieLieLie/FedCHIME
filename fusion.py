"""FedCHIME fusion layer, joint predictive laws and metrics.

The layer is attached to any trained federated forecaster. A joint law is stored as
    y = mu + sig * ( m + sqrt(s) * block_k noise + sqrt(v) * M P^{1/2} xi ),
which covers FedCHIME (M != 0), the block-diagonal law available to every baseline
(M = 0), and sensor-wise independence (diagonal blocks). Regional quantities are
computed from owner totals: their means and their K x K covariance per origin and
horizon, which is all that a region needs.
"""
import math

import numpy as np
import torch

import chime

DEV, DT = "cuda", torch.float64
CFG = dict(m=4096, rmax=48, energy=0.8, ridge=1e-2, key=20260413, rho="auto",
           sync=True, shrink=True, test=True, edge=1.0, block=True, gain=True, joint=True,
           scale="dynamic",      # common scale: dynamic (follows the shocks), static (one constant), unit (1)
           cal="forward",        # scales are calibrated with covariances that have not seen the calibration period; "reuse": they have
           stride=12,            # calibration messages are exchanged at every 12th origin only
           ctrl=None,            # controls without shocks: "scale" (one regional variance factor), "equi" (one common correlation)
           noise=0.0, miss=0.0, shift=0.0, part=1.0)
RHO = (0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
Q90 = 1.6448536


def residuals(P, pred, slim=False, clamp=8.0, half=False):
    """Innovations A [T,N,H], future errors U [T,N,H] and bookkeeping.

    A[t,i,l] is the standardized error, realized at the origin t, of the forecast
    that sensor i issued l+1 steps earlier. Errors of missing readings are set to 0,
    errors are clipped to +-8, and the first H origins of a period are dropped."""
    org, mu, sg = pred
    h, p, T = torch.arange(1, P.H + 1, device=DEV), P.H, len(org)
    ty = torch.half if half else torch.float32                               # half precision only for storage
    U = torch.empty(T, P.N, P.H, device=DEV, dtype=ty)
    M = torch.empty(T, P.N, P.H, device=DEV, dtype=torch.bool)
    Yk = None if slim else torch.empty(T, P.N, P.H, device=DEV, dtype=ty)
    for i in range(0, T, 4096):
        j = slice(i, i + 4096)
        Y = P.z[org[j][:, None] + h].transpose(1, 2)
        M[j] = P.m[org[j][:, None] + h].transpose(1, 2)
        U[j] = ((Y - mu[j]) / sg[j] * M[j]).clamp(-clamp, clamp).to(ty)
        if not slim:
            Yk[j] = Y.to(ty)
    A = torch.zeros(T, P.N, P.H, device=DEV, dtype=ty)
    for l in range(1, P.H + 1):
        A[l:, :, l - 1] = U[: T - l, :, l - 1]
    d = dict(org=org[p:], A=A[p:], U=U[p:], M=M[p:])
    return d if slim else dict(d, Y=Yk[p:], mu=mu[p:].to(ty), sg=sg[p:].to(ty))


def flat(x, g):
    return x[:, g].reshape(len(x), -1)


def acf_energy(X, nl):
    """Sum over lags of the mean squared autocorrelation (Bartlett inflation)."""
    X = X - X.mean(0)
    v = (X ** 2).mean(0)
    s = 0.0
    for l in range(1, nl):
        s += float((((X[l:] * X[:-l]).mean(0) / v) ** 2).mean())
    return 1 + 2 * s


class Chime:
    def __init__(self, P, cfg, cache=None):
        self.P, self.c, self.cache = P, cfg, cache
        self.g = [torch.as_tensor(x, device=DEV) for x in P.groups]

    def fit(self, parts):
        """parts = [older residuals, most recent residuals].

        1  fit on the older part; choose the noise floor and all scales on the recent part
        2  refit covariances and loadings on both parts and keep the chosen constants"""
        c, (old, new) = self.c, parts
        self.rho, forward = c["rho"] if c["gain"] else 0.0, c["cal"] == "forward"
        self.s = [1.0] * len(self.g)
        first = None
        if forward or self.rho == "auto":
            self._estimate([old], 0)
            first = self.info
        if self.rho == "auto":
            cal = {k: v[::c["stride"]] for k, v in new.items()}
            err = []
            for rho in RHO:
                self._local(rho)
                f = self.online(cal["A"])
                err.append(sum(float((((flat(cal["U"], g).to(DT) - fu.local_mean(flat(cal["A"], g), f))
                                       * flat(cal["M"], g)) ** 2).sum()) for fu, g in zip(self.fs, self.g)))
            self.rho = RHO[int(torch.tensor(err).argmin())]
        if forward:
            self._local(self.rho)
            self._calibrate(new)
        self._estimate(parts, 1)
        self._local(self.rho)
        if not forward:
            self._calibrate(new)
        self.info.update(rho=self.rho, vol=self.vol, own_scale=self.s, ctrl=self.k,
                         D1=first["D"] if first else 0, r1=first["rank"] if first else 0, T1=len(old["org"]), Tv=len(new["org"]))
        return self

    def _clients(self, parts, stage):
        c, key = self.c, (stage, self.c["ridge"], self.c["energy"])
        if self.cache is not None and key in self.cache:
            return self.cache[key]
        cls, Xs, infl = [], [], []
        for g in self.g:
            A, U = (torch.cat([flat(d[x], g).float() for d in parts]) for x in "AU")
            cl = chime.Client(A, U, ridge=c["ridge"], energy=c["energy"])
            cls.append(cl)
            Xs.append(cl.scores(torch.cat([A, U], 1)))
            infl.append(acf_energy(Xs[-1][:20000], 2 * self.P.H))
        if self.cache is not None and key[1:] == (CFG["ridge"], CFG["energy"]):
            self.cache[key] = (cls, Xs, infl)
        return cls, Xs, infl

    def _estimate(self, parts, stage):
        c = self.c
        org = torch.cat([d["org"] for d in parts])
        T = len(org)
        cls, Xs, infl = self._clients(parts, stage)
        self.cls, D = cls, sum(cl.d for cl in cls)
        if c["m"] == 0:
            self.L = [torch.zeros(cl.d, 1, device=DEV, dtype=DT) for cl in cls]
            self.info = dict(rank=0, D=D, T=T)
            return
        if c["m"] is None:              # reference with raw residuals uploaded (m = infinity)
            sk = [x.T / math.sqrt(T) for x in Xs]
        else:
            sk = chime.sketch_all(Xs, org, c["m"], c["key"], c["sync"], c["noise"], c["miss"], c["shift"], c["part"])
        Te = T / (sum(infl) / len(infl))
        m, minv = (1, 0.0) if c["m"] is None else (c["m"], 1.0 / c["m"])
        self.L, self.info = chime.factorize(sk, m, gam=lambda D: D * (minv + 1 / Te), rmax=c["rmax"],
                                            shrink=c["shrink"], test=c["test"], edge=c["edge"])
        self.info["Te"], self.info["T"] = Te, T

    def _local(self, rho):
        c = self.c
        self.fs = [chime.LocalFuser(cl, l, rho) for cl, l in zip(self.cls, self.L)]
        if not c["gain"]:           # ablation: static covariance, no use of innovations
            for f, cl in zip(self.fs, self.cls):
                Lz = torch.cat([f.La, f.M + f.R @ f.La])[f.pa:]
                f.R = torch.zeros_like(f.R)
                f.C = cl.S[f.pa:, f.pa:] - Lz @ Lz.T
                f.M, f.J, f.Lam = Lz, torch.zeros_like(f.J), torch.zeros_like(f.Lam)
        if not c["block"]:          # ablation: diagonal private predictive covariance (fitting still needs the full one)
            for f in self.fs:
                f.C = torch.diag(f.C.diagonal())
        for f, s in zip(self.fs, self.s):
            f.C = f.C * s
        self.F = chime.Fusion(self.fs)

    def online(self, A):
        return self.F.factor(sum(f.message(flat(A, g)) for f, g in zip(self.fs, self.g)))

    def _energy(self, f, lam):
        """Discounted energy of the broadcast factor relative to its stationary value; causal."""
        r = len(self.F.P)
        q = (f ** 2).sum(1) / (r - self.F.P.trace()).clamp(min=1e-6)
        k = torch.arange(200, device=DEV, dtype=DT)
        w = lam ** k
        x = torch.cat([q[:1].expand(199), q])
        return torch.nn.functional.conv1d(x[None, None], (w / w.sum()).flip(0)[None, None])[0, 0].clamp(min=1e-3)

    def _calibrate(self, d):
        """Scales of the private parts (one per owner) and of the common shocks.

        Every owner calibrates its private scale locally by the CRPS of its own sensors.
        The common scale minimizes the CRPS of the regional total at every 12th origin;
        error, private variance and response to the shocks are sums over owners."""
        f = self.online(d["A"])
        for k, (fu, g) in enumerate(zip(self.fs, self.g)):
            w = (flat(d["M"], g) * flat(d["sg"], g)).to(DT)
            r = flat(d["U"], g).to(DT) - fu.local_mean(flat(d["A"], g), f)
            a, b = fu.C.diagonal(), ((fu.M @ self.F.P) * fu.M).sum(1)
            grid = torch.logspace(-0.5, 0.3, 17).tolist()
            self.s[k] = min(grid, key=lambda q: float((crps_g(r, 0.0, (q * a + b).sqrt()) * w).sum()))
            fu.C = fu.C * self.s[k]
        self.vol, self.k = (0.0, 0.0, 1.0), None
        shocks = self.info["rank"] > 0 and self.c["scale"] != "unit"
        if not shocks and not self.c["ctrl"]:
            return
        i = torch.arange(0, len(f), self.c["stride"], device=DEV)
        sub = {k: v[i] for k, v in d.items()}
        law = self._law(sub, f[i], torch.ones(len(i), device=DEV))
        mean, vk, R = owner_parts(self.P, sub, law)
        M = sub["M"].float()
        ok = M.sum(1) > 0.5 * self.P.N
        e = ((sub["Y"].float() * self.P.sd[None, :, None] * M).sum(1) - mean.sum(-1))[ok]
        vp = vk.sum(-1)[ok]
        loss = lambda v: float(crps_g(e, 0.0, v.clamp(min=1e-12).sqrt()).mean())
        if self.c["ctrl"] == "scale":
            self.k = min(torch.logspace(-0.5, 1.3, 37).tolist(), key=lambda q: loss(q * vp))
        elif self.c["ctrl"] == "equi":
            co = (vk.sqrt().sum(-1) ** 2)[ok]
            self.k = min(np.linspace(0, 1, 41).tolist(), key=lambda q: loss((1 - q) * vp + q * co))
        if not shocks:
            return
        Rs = R.sum(2).to(DT)
        vc = torch.einsum("thr,rs,ths->th", Rs, law["P"], Rs).float()[ok]
        row = torch.arange(len(i), device=DEV)[:, None].expand_as(ok)[ok]
        best = None
        for b in ((0.0, 0.25, 0.5, 0.75, 1.0) if self.c["scale"] == "dynamic" and self.c["gain"] else (0.0,)):
            for l in ((0.0, 0.5, 0.8, 0.9, 0.95, 0.98) if b else (0.0,)):
                q = (self._energy(f, l)[i] ** b).float()[row] if b else 1.0
                for a in torch.logspace(-0.5, 0.7, 13).tolist():
                    c = loss(vp + a * q * vc)
                    if best is None or c < best[0]:
                        best = (c, (b, l, a))
        self.vol = best[1]

    def _law(self, d, f, v):
        m = torch.zeros_like(d["mu"]).float()
        for fu, g in zip(self.fs, self.g):
            m[:, g] = fu.local_mean(flat(d["A"], g), f).reshape(len(m), len(g), -1).float()
        one = torch.ones(len(m), device=DEV)
        return dict(kind="block", m=m, s=one, v=v.float(), C=[fu.C for fu in self.fs], M=[fu.M for fu in self.fs],
                    P=self.F.P, g=self.g, f=f, split=not self.c["joint"])

    def law(self, d):
        """Uses, for the origin t, only errors that are realized at t; tests.py checks the prefix invariance."""
        f = self.online(d["A"])
        b, l, a = self.vol
        law = self._law(d, f, a * self._energy(f, l) ** b if b else torch.full((len(f),), a, device=DEV, dtype=DT))
        if self.c["ctrl"] == "scale":
            law["s"] = law["s"] * self.k
        if self.c["ctrl"] == "equi":
            law["equi"] = self.k
        return law


def block_law(P, parts, d, diag=False):
    """What any federated forecaster can state: each owner's residual covariance, no coupling."""
    g = [torch.as_tensor(x, device=DEV) for x in P.groups]
    C, m = [], torch.zeros_like(d["mu"])
    for i in g:
        U = torch.cat([flat(q["U"], i).to(DT) for q in parts])
        mean = U.mean(0)
        S = (U - mean).T @ (U - mean) / len(U)
        S = S + 1e-2 * S.diagonal().mean() * torch.eye(len(S), device=DEV, dtype=DT)
        C.append(torch.diag(S.diagonal()) if diag else S)
        m[:, i] = mean.reshape(len(i), -1).float()
    one = torch.ones(len(m), device=DEV)
    return dict(kind="block", m=m, s=one, v=one, C=C, M=[torch.zeros(len(c), 1, device=DEV, dtype=DT) for c in C],
                P=torch.eye(1, device=DEV, dtype=DT), g=g)


def chime_law(P, parts, d, cfg=None, cache=None):
    """Fit the fusion layer on `parts` and return the joint law of the origins in d."""
    ch = Chime(P, {**CFG, **(cfg or {})}, cache).fit(parts)
    return ch.law(d), ch


# ---------------------------------------------------------------- owner totals
def owner_parts(P, d, law, mask=True):
    """Block law: mean [T,H,K], private variance [T,H,K] and shock response [T,H,K,r] of the owners' totals."""
    W = P.sd[None, :, None] * (d["M"].float() if mask else 1.0) * torch.ones_like(d["mu"]).float()
    mu, vk, R = [], [], []
    for C, M, g in zip(law["C"], law["M"], law["g"]):
        n = len(g)
        mu.append(((d["mu"][:, g] + d["sg"][:, g] * law["m"][:, g]) * W[:, g]).sum(1))
        ww = W[:, g] * d["sg"][:, g]
        Cd = C.reshape(n, P.H, n, P.H).diagonal(dim1=1, dim2=3).float()               # n,n,H
        vk.append((torch.einsum("tih,ijh->tjh", ww, Cd) * ww).sum(1))
        R.append(torch.einsum("tih,ihr->thr", ww, M.reshape(n, P.H, -1).float()))
    return torch.stack(mu, -1), torch.stack(vk, -1), torch.stack(R, 2)


def owner_law(P, d, law, mask=True, chunk=2048):
    """Mean [T,H,K] and covariance [T,H,K,K] of the owners' totals (physical units, sensor means removed)."""
    mu, cov = [], []
    if law["kind"] == "full":
        own = torch.zeros(P.N, P.K, device=DEV, dtype=DT)
        for k, g in enumerate(P.groups):
            own[torch.as_tensor(g, device=DEV), k] = 1
        W = (P.sd[None, :, None] * (d["M"].float() if mask else 1.0) * torch.ones_like(d["mu"])).to(DT)
        mu = torch.einsum("tih,ik->thk", law["mean"].to(DT) * W, own)
        W = W * d["sg"].to(DT)
        cov = torch.zeros(len(W), P.H, P.K, P.K, device=DEV)
        for h in range(P.H):
            for k, g in enumerate(P.groups):
                g = torch.as_tensor(g, device=DEV)
                cov[:, h, k] = ((W[:, g, h] @ law["cov"][h][g]) * W[:, :, h] @ own).float()
        return mu.float(), cov
    for i in range(0, len(d["mu"]), chunk):
        j = slice(i, i + chunk)
        sub = dict(M=d["M"][j], mu=d["mu"][j], sg=d["sg"][j])
        a, v, R = owner_parts(P, sub, {**law, "m": law["m"][j]}, mask)
        v = v * law["s"][j][:, None, None]
        if law.get("como") or law.get("equi") is not None:
            q = 1.0 if law.get("como") else law["equi"]
            sd = v.sqrt()
            c = q * sd[..., None] * sd[..., None, :] + (1 - q) * torch.diag_embed(v)
        else:
            c = law["v"][j][:, None, None, None] * torch.einsum("thkr,rs,thjs->thkj", R, law["P"].float(), R)
            if law.get("split"):          # shocks enter every owner as independent copies
                c = torch.diag_embed(c.diagonal(dim1=-2, dim2=-1))
            c = c + torch.diag_embed(v)
        mu.append(a), cov.append(c)
    return torch.cat(mu), torch.cat(cov)


def owner_truth(P, d):
    """Observed totals and numbers of valid sensors per owner, [T,H,K]."""
    M = d["M"].float()
    Y = d["Y"].float() * P.sd[None, :, None] * M
    g = [torch.as_tensor(x, device=DEV) for x in P.groups]
    return torch.stack([Y[:, i].sum(1) for i in g], -1), torch.stack([M[:, i].sum(1) for i in g], -1)


def merged(P):
    """For s = 1, 2, 4, 8, 16: indicator of every owner merged with its s-1 nearest owners.

    Without published coordinates the owners are merged in index order, which has no spatial meaning."""
    c, K = P.d["coords"], P.K
    if c is None:
        near = np.array([[(k + j) % K for j in range(K)] for k in range(K)])
    else:
        cc = np.stack([c[g].mean(0) for g in P.groups])
        near = np.argsort(((cc[:, None] - cc[None]) ** 2).sum(-1), 1)
    out = {}
    for s in (1, 2, 4, 8, 16):
        if s <= K:
            B = torch.zeros(K if s < K else 1, K, device=DEV)
            for k in range(len(B)):
                B[k, torch.as_tensor(near[k, :s].copy(), device=DEV)] = 1
            out[s] = B
    return out


# ---------------------------------------------------------------- sampling and metrics
def crps_g(y, mu, s):
    z = (y - mu) / s
    return s * (z * torch.erf(z / 2 ** 0.5) + 2 * torch.exp(-z * z / 2) / (2 * math.pi) ** 0.5 - 1 / math.pi ** 0.5)


def sample(P, d, law, idx, S, gen):
    """S joint draws at the origins idx, [len(idx), S, N, H], owner-standardized units."""
    B, H = len(idx), P.H
    if law["kind"] == "full":
        ch = torch.linalg.cholesky(law["cov"] + 1e-8 * torch.eye(P.N, device=DEV, dtype=DT)).float()
        e = torch.randn(B, S, P.N, H, device=DEV, generator=gen)
        return law["mean"][idx][:, None] + d["sg"][idx][:, None] * torch.einsum("hij,bsjh->bsih", ch, e)
    out = torch.zeros(B, S, P.N, H, device=DEV)
    ch_f, r = torch.linalg.cholesky(law["P"]).T.float(), law["P"].shape[0]
    draw = lambda: torch.randn(B, S, r, device=DEV, generator=gen) @ ch_f * law["v"][idx].sqrt()[:, None, None]
    f = draw()
    for C, M, g in zip(law["C"], law["M"], law["g"]):
        n = len(g)
        ch = torch.linalg.cholesky(C + 1e-8 * torch.eye(len(C), device=DEV, dtype=DT)).float()
        e = torch.randn(B, S, n * H, device=DEV, generator=gen) @ ch.T * law["s"][idx].sqrt()[:, None, None]
        out[:, :, g] = (e + (draw() if law.get("split") else f) @ M.T.float()).reshape(B, S, n, H)
    return d["mu"][idx][:, None] + d["sg"][idx][:, None] * (law["m"][idx][:, None] + out)


def marginals(P, d, law):
    if law["kind"] == "full":
        v = law["cov"].diagonal(dim1=1, dim2=2).T.float()
        return law["mean"], v[None] * d["sg"] ** 2
    a, b = torch.zeros(P.N, P.H, device=DEV), torch.zeros(P.N, P.H, device=DEV)
    for C, M, g in zip(law["C"], law["M"], law["g"]):
        a[g] = C.diagonal().reshape(len(g), P.H).float()
        b[g] = ((M @ law["P"]) * M).sum(1).reshape(len(g), P.H).float()
    return d["mu"] + d["sg"] * law["m"], d["sg"] ** 2 * (law["s"][:, None, None] * a + law["v"][:, None, None] * b)


def sensor_errors(P, d, law, j):
    """Errors, scales and validity of the origins j in physical units."""
    sub = dict(mu=d["mu"][j], sg=d["sg"][j])
    l = {**law, "mean": law["mean"][j]} if law["kind"] == "full" else {**law, "m": law["m"][j], "s": law["s"][j], "v": law["v"][j]}
    mu, var = marginals(P, sub, l)
    sd = P.sd[None, :, None]
    return (d["Y"][j] - mu) * sd, var.sqrt() * sd, d["M"][j].float()


def _regional(e, s, ok):
    """Mean CRPS, coverage by horizon and width of regional errors e with scales s on the scored cells ok."""
    e, s, w = torch.where(ok, e, torch.zeros_like(e)), torch.where(ok, s.clamp(min=1e-6), torch.ones_like(s)), ok.float()
    c = crps_g(e, torch.zeros_like(e), s) * w
    return e, s, w, c, ((e.abs() <= Q90 * s).float() * w).sum(0) / w.sum(0).clamp(min=1)


@torch.no_grad()
def metrics(P, d, law, n_es=256, S=100, rich=False, detail=False, es_seed=0):
    """Scores of one joint law. Returns (scalars, per-origin series, details).

    rich=True adds merged sub-regions, scores of the vector of owner totals and a region with fixed membership."""
    M, T, acc = d["M"].float(), len(d["org"]), []
    for i in range(0, T, 2048):                                              # sensor level, in chunks of origins
        e, s, w = sensor_errors(P, d, law, slice(i, i + 2048))
        acc.append(torch.stack([(q * w).sum((1, 2)) for q in (e.abs(), e ** 2, crps_g(e, 0.0, s), (e.abs() <= Q90 * s).float(), torch.ones_like(e))]).double())
        del e, s, w
    a_, q_, c_, i_, n_ = torch.cat(acc, 1)
    tot = n_.sum()
    out = dict(MAE=float(a_.sum() / tot), RMSE=float((q_.sum() / tot).sqrt()), CRPS=float(c_.sum() / tot), PICP=float(i_.sum() / tot))
    ser = dict(org=d["org"], c=c_, a=a_, n=n_)
    # region: mean of all sensors that are valid at the target time; cells with at most half of them are not scored
    om, ov = owner_law(P, d, law)
    oy, on = owner_truth(P, d)
    nv = on.sum(-1)
    ok = nv > 0.5 * P.N
    re, rs, w, rc, cov = _regional((oy - om).sum(-1) / nv.clamp(min=1), ov.sum((-1, -2)).clamp(min=0).sqrt() / nv.clamp(min=1), ok)
    out.update(R_CRPS=float(rc.sum() / w.sum()), R_RMSE=float(((re ** 2 * w).sum() / w.sum()).sqrt()), R_PICP=float(cov.mean()),
               R_W90=float((2 * Q90 * rs * w).sum() / w.sum()), R_CE=float((cov - 0.9).abs().mean()), R_keep=float(w.mean()))
    ser.update(rc=rc.sum(1), rn=w.sum(1), rin=((re.abs() <= Q90 * rs).float() * w).sum(1))
    # energy score over all sensors: all horizons as one vector, and per horizon
    gen = torch.Generator(device=DEV).manual_seed(es_seed)
    idx = torch.linspace(0, T - 1, n_es, device=DEV).long()
    es, eh = [], []
    if law.get("equi") is None and not law.get("como"):                       # both define owner totals only
        for j in idx.split(32):
            x = sample(P, d, law, j, S, gen)
            mk = M[j][:, None]
            a, b = ((x - d["Y"][j][:, None]) * mk) ** 2, ((x - x.flip(1)) * mk) ** 2
            for dims, box in (((2, 3), es), ((2,), eh)):
                n = (mk.sum(dims) + 1e-6).sqrt()
                q = ((a.sum(dims).sqrt() - 0.5 * b.sum(dims).sqrt()) / n).mean(1)
                box.append(q if q.dim() == 1 else q.mean(1))
        es, eh = torch.cat(es), torch.cat(eh)
        out.update(ES=float(es.mean()), ES_h=float(eh.mean()))
        ser.update(es=es, es_org=d["org"][idx])
    if rich:
        for k, B in merged(P).items():
            if k == P.K:
                continue
            v = torch.einsum("bk,thkj,bj->thb", B, ov, B).clamp(min=0).sqrt()
            n = on @ B.T
            o = n > 0.5 * (B @ P.n_k)
            _, _, wb, cb, _ = _regional(((oy - om) @ B.T) / n.clamp(min=1), v / n.clamp(min=1), o)
            i = ((((oy - om) @ B.T).abs() <= Q90 * v) & o).float()
            out[f"S{k}_CRPS"], out[f"S{k}_PICP"] = float(cb.sum() / wb.sum()), float((i.sum((0, 1)) / wb.sum((0, 1))).mean())
        # vector of owner totals per horizon, in units of the summed standard deviations of the owner's sensors
        u = torch.stack([P.sd[torch.as_tensor(g, device=DEV)].sum() for g in P.groups])
        j = torch.linspace(0, T - 1, 512, device=DEV).long()
        good = ok[j]
        V = (ov[j] / u[:, None] / u).to(DT)
        w, Q = torch.linalg.eigh(V)                                         # V may be singular: intersection bound, origins without any reading
        z = torch.einsum("sjhk,jhlk->sjhl", torch.randn(200, *V.shape[:3], device=DEV, generator=gen, dtype=DT), Q * w.clamp(min=0).sqrt()[..., None, :])
        r = ((oy - om)[j] / u).to(DT)
        a = (z - r).norm(dim=-1).mean(0) - 0.5 * (z - z.flip(0)).norm(dim=-1).mean(0)
        dif = lambda x: (x[..., :, None] - x[..., None, :]).abs().sqrt()
        vs = ((dif(r) - sum(dif(q) for q in z) / len(z)) ** 2).mean((-1, -2))
        out.update(O_ES=float(a[good].mean() / math.sqrt(P.K)), O_VS=float(vs[good].mean()))
        # region with fixed membership: the forecast ignores the mask; scored where at least 95 % of the sensors report
        if not bool(d["M"].all()):
            fm, fv = owner_law(P, d, law, mask=False)
            o = nv >= 0.95 * P.N
            _, _, wf, cf, fc = _regional(oy.sum(-1) / nv.clamp(min=1) - fm.sum(-1) / P.N, fv.sum((-1, -2)).clamp(min=0).sqrt() / P.N, o)
            _, _, _, cm, mc = _regional(re, rs, o)
            out.update(F_CRPS=float(cf.sum() / wf.sum()), F_PICP=float(fc.mean()), F_keep=float(wf.mean()),
                       F_ref=float(cm.sum() / wf.sum()), F_ref_PICP=float(mc.mean()))
        else:
            out.update(F_CRPS=out["R_CRPS"], F_PICP=out["R_PICP"], F_keep=1.0, F_ref=out["R_CRPS"], F_ref_PICP=out["R_PICP"])
    ser = {k: v.float().cpu().numpy() if v.is_floating_point() else v.cpu().numpy() for k, v in ser.items()}
    if not detail:
        return out, ser, None
    return out, ser, dict(re=re.cpu().numpy(), rs=rs.cpu().numpy(), ok=ok.cpu().numpy(), rcov_h=cov.cpu().numpy(), own=(om, ov, oy, on))

"""FedCHIME: common-shock information fusion via synchronized multiplier sketches.

Notation follows the paper. Client k owns q_k = n_k (p + H) standardized
quantities z_k = (a_k, u_k): a_k are the innovations known at the forecast
origin, u_k the future forecast errors. All functions run on the GPU.

Client side : local covariance, whitening, event-synchronized sketch.
Server side : off-diagonal factorization of the sketch, additive online fusion.
"""
import math

import torch

DT = torch.float64


def event_multipliers(stamps, m, key, device, chunk=4096, blind=False):
    """Rows omega_t in R^m generated from (key, public time stamp) only.

    Each row depends only on its own stamp, so clients that never communicate
    draw identical multipliers for identical events. A counter-based hash is
    used, hence stamps may be missing or arrive in any order.
    blind=True ignores the stamp (ablation: unsynchronized multipliers).
    """
    s = stamps.to(torch.int64).to(device)
    if blind:
        g = torch.Generator(device=device).manual_seed(int(key))
        return torch.randn(len(s), m, generator=g, device=device, dtype=torch.float32)
    j = torch.arange(m, device=device, dtype=torch.int64)
    out, chunk = [], max(1, min(chunk, 2 ** 23 // m))        # bounded memory; rows do not depend on the chunk size
    for i in range(0, len(s), chunk):
        x = s[i:i + chunk, None] * 1000003 + j * 7919 + int(key) * 104729

        def mix(v, c):  # splitmix-style integer mixing in wrap-around int64
            v = (v ^ ((v >> 30) & 0x3FFFFFFFF)) * -4658895280553007687
            v = (v ^ ((v >> 27) & 0x1FFFFFFFFF)) * -7723592293110705685
            return (v ^ ((v >> 31) & 0x1FFFFFFFF)) + c
        b1, b2 = mix(x, 0), mix(x + 6148914691236517205, 0)
        u1 = ((b1 >> 11) & ((1 << 52) - 1)).to(DT) / float(1 << 52)
        u2 = ((b2 >> 11) & ((1 << 52) - 1)).to(DT) / float(1 << 52)
        out.append((torch.sqrt(-2 * torch.log(u1.clamp(min=1e-15))) * torch.cos(2 * math.pi * u2)).float())
    return torch.cat(out)


class Client:
    """Local statistics of one sensor owner."""

    def __init__(self, A, U, ridge=1e-3, energy=0.95, dmax=None):
        Z = torch.cat([A, U], 1).to(DT)
        self.pa, self.q = A.shape[1], Z.shape[1]
        self.mean = Z.mean(0)
        Zc = Z - self.mean
        T = len(Z)
        S = Zc.T @ Zc / T
        S = S + ridge * S.diagonal().mean() * torch.eye(self.q, device=S.device, dtype=DT)
        self.S = S
        w, V = torch.linalg.eigh(S)
        w, V = w.flip(0), V.flip(1)
        c = torch.cumsum(w, 0) / w.sum()
        d = int((c < energy).sum()) + 1
        if dmax:
            d = min(d, dmax)
        self.W = (V[:, :d] / w[:d].sqrt()).T          # d x q, whitening
        self.back = V[:, :d] * w[:d].sqrt()            # q x d, Cov(z, x)
        self.d, self.T = d, T

    def scores(self, Z):
        return ((Z.to(DT) - self.mean) @ self.W.T).float()


def sketch_all(Xs, stamps, m, key, sync=True, noise=0.0, miss=0.0, shift=0.0, part=1.0, chunk=4096):
    """S_k = T^{-1/2} sum_t x_{k,t} omega_t^T for all clients.

    In deployment each owner generates omega_t itself from (key, stamp); the
    simulation draws the identical rows once. sync=False gives every client its
    own multipliers. Stress tests: miss = share of events each client loses at
    random, shift = share of clients whose clock is late by one step, part =
    share of clients that take part in the sketch.
    """
    T, dev, K = len(stamps), stamps.device, len(Xs)
    S = [torch.zeros(x.shape[1], m, device=dev) for x in Xs]
    gen = torch.Generator(device=dev).manual_seed(int(key) + 17)
    late = set(torch.randperm(K, generator=gen, device=dev)[: round(shift * K)].tolist())
    absent = set(torch.randperm(K, generator=gen, device=dev)[: K - round(part * K)].tolist())
    keep = [(torch.rand(T, 1, device=dev, generator=gen) >= miss).float() for _ in Xs] if miss else None
    for i in range(0, T, chunk):
        w = event_multipliers(stamps[i:i + chunk], m, key, dev) if sync else None
        wl = event_multipliers(stamps[i:i + chunk] + 1, m, key, dev) if late else None
        for k, x in enumerate(Xs):
            if not sync:
                w = event_multipliers(stamps[i:i + chunk], m, key + 7001 * (k + 1) + i, dev, blind=True)
            y = x[i:i + chunk]
            if keep:
                y = y * keep[k][i:i + chunk]
            S[k] += y.T @ (wl if k in late else w)
    for k in range(K):
        S[k] = S[k] / (math.sqrt(T) * (float(keep[k].mean()) if keep else 1.0)) * (k not in absent)
    return [s + noise * torch.randn(s.shape, device=dev, generator=gen) for s in S] if noise > 0 else S


def factorize(sketches, m, gam, rmax=48, shrink=True, test=True, edge=1.0):
    """Common loadings from the off-diagonal blocks of the sketch Gram matrix.

    Diagonal blocks carry no information on cross-client dependence and are left
    out. The cutoff and the weights are guided by a surrogate, the single-layer spiked
    Wishart matrix with aspect ratio g = gam(D): there, a component of strength lam is
    observed at w = lam + g + g/lam, separates from the bulk edge 2 sqrt(g) + g only if
    lam > sqrt(g), and its eigenvector has squared cosine (1 - g/lam^2) / (1 + g/lam)
    with the true one. For the statistic used here (local whitening, two sampling layers,
    empty diagonal blocks) the cutoff is a heuristic without a stated error level.

    shrink=False keeps the selected directions and replaces only their weights by the
    observed eigenvalues; test=False also drops the cutoff; edge multiplies the cutoff.
    """
    dims = [s.shape[0] for s in sketches]
    D = sum(dims)
    S = torch.cat(sketches).to(DT)
    G = S @ S.T / m
    blocks, o = [], 0
    for d in dims:
        blocks.append((o, o + d))
        G[o:o + d, o:o + d] = 0
        o += d
    g = gam(D)
    eig0, V = torch.linalg.eigh(G)
    eig0, V = eig0.flip(0), V.flip(1)[:, :rmax]
    w = eig0[:rmax]
    thr = edge * (2 * math.sqrt(g) + g)
    lam = w.clamp(min=0)
    if shrink:
        v = (w - g).clamp(min=2 * math.sqrt(g))
        sp = (v + (v * v - 4 * g).clamp(min=0).sqrt()) / 2
        lam = sp * ((1 - g / sp ** 2) / (1 + g / sp)).clamp(min=0)
    if test:
        lam = lam * (w > thr)
    r = int((lam > 0).sum())
    L = V[:, :r] * lam[:r].sqrt() if r else torch.zeros(D, 1, device=S.device, dtype=DT)
    return [L[a:b] for a, b in blocks], dict(rank=r, eig0=eig0[:64].tolist(), lam=lam.tolist(), thr=thr, g=g, D=D)


class LocalFuser:
    """Everything client k needs online once it has received its own loading block."""

    def __init__(self, cl, Lx, rho=0.0, cap=0.995):
        U, s, Vh = torch.linalg.svd(Lx, full_matrices=False)
        Lx = (U * s.clamp(max=math.sqrt(cap))) @ Vh       # keeps Psi_k positive definite
        L = cl.back @ Lx
        self.set(cl, L, rho)

    def set(self, cl, L, rho=0.0):
        pa = cl.pa
        P = cl.S - L @ L.T
        La, Lu = L[:pa], L[pa:]
        Paa, Pua, Puu = P[:pa, :pa], P[pa:, :pa], P[pa:, pa:]
        # rho: noise floor of the evidence, i.e. a is read as a noisy record of the innovation
        ch = torch.linalg.cholesky(Paa + rho * torch.eye(pa, device=Paa.device, dtype=DT))
        self.R = torch.cholesky_solve(Pua.T, ch).T                # local gain
        self.J = torch.cholesky_solve(La, ch)                     # pa x r
        self.Lam = La.T @ self.J                                  # additive information matrix
        self.M = Lu - self.R @ La                                 # response to the common factor
        self.C = Puu - self.R @ Pua.T                             # private predictive covariance
        self.La, self.pa = La, pa
        self.mean = cl.mean

    def message(self, A):
        """Per-origin upload: the r-dimensional information vector."""
        return (A.to(DT) - self.mean[: self.pa]) @ self.J

    def local_mean(self, A, f):
        a = A.to(DT) - self.mean[: self.pa]
        return self.mean[self.pa:] + a @ self.R.T + f @ self.M.T


class Fusion:
    """Server state: only sums over clients are ever used."""

    def __init__(self, fusers):
        r = fusers[0].Lam.shape[0]
        self.Lam = torch.eye(r, device=fusers[0].Lam.device, dtype=DT) + sum(f.Lam for f in fusers)
        self.P = torch.linalg.inv(self.Lam)

    def factor(self, eta):
        return eta @ self.P                        # conditional mean of the common factor

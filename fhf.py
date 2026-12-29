"""FHF with MinT(shrink) reconciliation (federated hierarchical forecasting).

Owners upload their raw residual series; the coordinator estimates a shrunk
covariance over all sensors and owner totals and reconciles the base forecasts.
The joint law uses the full residual correlation with the owners' time-varying
scales, which is more favourable to this baseline than a static covariance.
"""
import torch

DEV, DT = "cuda", torch.float64


def shrink_cov(E):
    """Schaefer-Strimmer shrinkage of the correlation towards the identity."""
    T = len(E)
    s = E.pow(2).mean(0).sqrt().clamp(min=1e-9)
    X = E / s
    R = X.T @ X / T
    v = ((X ** 2).T @ (X ** 2) / T - R ** 2) / T
    off = ~torch.eye(len(R), dtype=torch.bool, device=E.device)
    lam = (v[off].sum() / R[off].pow(2).sum()).clamp(0, 1)
    R = (1 - lam) * R
    R.fill_diagonal_(1.0)
    return R, s, float(lam)


def total_forecasts(P, d_fit, d):
    """Ridge autoregression of every owner's total on its last L values and the time of day."""
    sd = P.sd
    tot = torch.stack([(P.z[:, g] * sd[g]).sum(1) for g in P.groups], 1).to(DT)
    mu, s = tot[:P.t1].mean(0), tot[:P.t1].std(0)
    tot = (tot - mu) / s
    a = 2 * torch.pi * P.tod.to(DT) / P.spd

    def feats(t):
        o = torch.arange(-P.L + 1, 1, device=DEV)
        c = torch.stack([torch.ones_like(a[t])] + [f(j * a[t]) for j in (1, 2) for f in (torch.sin, torch.cos)], 1)
        return tot[t[:, None] + o], c
    h = torch.arange(1, P.H + 1, device=DEV)
    x, c = feats(d_fit["org"])
    xq, cq = feats(d["org"])
    fit, out = [], []
    for k in range(P.K):
        X = torch.cat([x[..., k], c], 1)
        Y = tot[d_fit["org"][:, None] + h, k]
        B = torch.linalg.solve(X.T @ X + 1e-3 * len(X) * torch.eye(X.shape[1], device=DEV, dtype=DT), X.T @ Y)
        fit.append(X @ B * s[k])
        out.append(torch.cat([xq[..., k], cq], 1) @ B * s[k])
    return torch.stack(fit, 1), torch.stack(out, 1)                 # [T,K,H], centred physical units


def law(P, parts, d):
    f = dict(org=torch.cat([p["org"] for p in parts]))
    T1, T2 = total_forecasts(P, f, d)
    sd = P.sd[None, :, None].to(DT)
    C = torch.zeros(P.K, P.N, device=DEV, dtype=DT)
    for k, g in enumerate(P.groups):
        C[k, torch.as_tensor(g, device=DEV)] = 1
    S = torch.cat([torch.eye(P.N, device=DEV, dtype=DT), C])
    mean = torch.zeros_like(d["mu"])
    cov = torch.zeros(P.H, P.N, P.N, device=DEV, dtype=DT)
    for h in range(P.H):
        Y, mu, sg, M = (torch.cat([p[k][..., h].float() for p in parts]) for k in ("Y", "mu", "sg", "M"))
        eb = ((Y - mu) * M).to(DT) * sd[..., 0]
        et = Y.to(DT) * sd[..., 0] @ C.T - T1[..., h]
        R, s, _ = shrink_cov(torch.cat([eb, et], 1))
        Wi = torch.linalg.inv(R) / s[:, None] / s
        G = torch.linalg.solve(S.T @ Wi @ S, S.T @ Wi)
        base = torch.cat([d["mu"][..., h].to(DT) * sd[..., 0], T2[..., h]], 1)
        mean[..., h] = (base @ G.T / sd[..., 0]).float()
        fitm = torch.cat([mu.to(DT) * sd[..., 0], T1[..., h]], 1) @ G.T / sd[..., 0]
        r = (((Y.to(DT) - fitm) / sg) * M).clamp(-8, 8)
        R, s, _ = shrink_cov(r)
        cov[h] = R * s[:, None] * s
    return dict(kind="full", mean=mean, cov=cov)

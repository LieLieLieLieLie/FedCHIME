"""Check Gaussian sketch variance and distributed conditioning on five panels.

Run python check_theory.py after stages 0 and 4. The calculation uses the
same training/validation scores and the same fixed horizon-12 direction as
the regional experiment in theory.py. No backbone is trained here.
"""
import math
import os
import pickle

import gpu
import torch

import fusion
import run_all
from data import DATASETS, Panel
from paths import MOD
from suites import ckpt, selected


def projected_covariance(panel, parts):
    """Covariance B of the K projected scores, before spectral fitting."""
    layer = fusion.Chime(panel, dict(fusion.CFG))
    clients, scores, _ = layer._clients(parts, 1)
    columns = []
    for cl, x, indices in zip(clients, scores, layer.g):
        # A fixed total in score coordinates. No origin-dependent forecast scale.
        back = cl.back[cl.pa:].reshape(len(indices), panel.H, -1)[:, -1, :]
        q = back.T @ panel.sd[indices].double()
        z = x.double()
        columns.append((z - z.mean(0)) @ q)
    y = torch.stack(columns, dim=1)
    return y.T @ y / len(y)


def relative_sd(B, m):
    """Gaussian prediction with known diagonal blocks and a fixed direction."""
    J = torch.ones_like(B) - torch.eye(len(B), dtype=B.dtype, device=B.device)
    V = B.sum()
    if m < 1 or float(V) <= 0:
        raise ValueError("The sketch width and regional variance must be positive")
    JB = J @ B
    return float((2.0 * torch.trace(JB @ JB).clamp_min(0) / m).sqrt() / V)


def dense_reference(panel, layer, test):
    """Condition a dense Gaussian from the fitted loadings, independently of the gains."""
    idx = torch.linspace(0, len(test["A"]) - 1, 4, device="cuda").long()
    # Keep the complete history in the causal calibration filter.
    vol = layer.law(test)["v"][idx]
    d = {k: v[idx] for k, v in test.items()}
    la, lu, aa, ua, uu, a, u = [], [], [], [], [], [], []
    for cl, raw, g in zip(layer.cls, layer.L, layer.g):
        U, sv, Vh = torch.linalg.svd(raw, full_matrices=False)
        L = cl.back @ ((U * sv.clamp_max(math.sqrt(0.995))) @ Vh)
        private = cl.S - L @ L.T
        torch.linalg.cholesky(private)
        n = cl.pa
        la.append(L[:n])
        lu.append(L[n:])
        aa.append(private[:n, :n])
        ua.append(private[n:, :n])
        uu.append(private[n:, n:])
        a.append(fusion.flat(d["A"], g).double() - cl.mean[:n])
        u.append(cl.mean[n:])
    La, Lu = torch.cat(la), torch.cat(lu)
    Saa = torch.block_diag(*aa) + La @ La.T
    Saa.diagonal().add_(layer.rho)
    Sua = torch.block_diag(*ua) + Lu @ La.T
    gain = torch.cholesky_solve(Sua.T, torch.linalg.cholesky(Saa)).T
    mean = torch.cat(u) + torch.cat(a, 1) @ gain.T
    cov = torch.block_diag(*uu) + Lu @ Lu.T - gain @ Sua.T

    # Undo only the owner-specific scale already applied to each private block.
    fhat = layer.online(d["A"])
    local = [f.local_mean(fusion.flat(d["A"], g), fhat)
             for f, g in zip(layer.fs, layer.g)]
    C = torch.block_diag(*[f.C / s for f, s in zip(layer.fs, layer.s)])
    M = torch.cat([f.M for f in layer.fs])
    common = M @ layer.F.P @ M.T
    dm = float((mean - torch.cat(local, 1)).abs().max())
    dc = float((cov - (C + common)).abs().max())

    # Now compare the fully calibrated regional variance in physical units.
    law = layer.law(d)
    law["v"] = vol
    _, owner_cov = fusion.owner_law(panel, d, law, mask=False)
    total = owner_cov.sum((-1, -2)).double()
    private = torch.block_diag(*[f.C for f in layer.fs])
    eye = torch.eye(panel.H, device="cuda", dtype=torch.float64)
    errors = []
    for j in range(len(idx)):
        weights = []
        for g in layer.g:
            scale = (panel.sd[g, None] * d["sg"][j, g]).double()
            weights.append((scale.unsqueeze(2) * eye).reshape(-1, panel.H))
        W = torch.cat(weights)
        dense = (W * ((private + vol[j] * common) @ W)).sum(0)
        errors.append(float(((dense - total[j]).abs() / dense).max()))
    dv = max(errors)
    if not (dm < 1e-8 and dc < 1e-8 and dv < 2e-5):
        raise ArithmeticError(f"{panel.name}: dense comparison failed: {dm}, {dc}, {dv}")
    return dm, dc, dv


@torch.no_grad()
def main():
    gpu.cap()
    with open(os.path.join(MOD, "theory.pkl"), "rb") as f:
        records = pickle.load(f)["regional"]
    for dataset in DATASETS:
        gpu.guard()
        name = selected(dataset, 0)
        if not os.path.isfile(ckpt(dataset, "geo16", name, 0)):
            raise FileNotFoundError(f"{dataset}: run stage 0 before this check")
        panel = Panel(dataset, seed=0)
        parts, test, _ = run_all.prepare(panel, name, 0, "test")
        B = projected_covariance(panel, parts)
        ratio = float(B.trace() / B.sum())
        print("network m raw_pred raw_obs exact_blocks_pred exact_blocks_obs")
        for _, tag, m, stored, _, raw, _, corrected in records[dataset]:
            if tag != "total":
                continue
            if not math.isclose(ratio, stored, rel_tol=1e-4):
                raise ValueError(f"{dataset}: theoretical check and saved direction differ")
            print(dataset, m, f"{math.sqrt(2 / m):.6f} {raw:.6f}",
                  f"{relative_sd(B, m):.6f} {corrected:.6f}", flush=True)
        layer = fusion.Chime(panel, dict(fusion.CFG)).fit(parts)
        del parts
        dm, dc, dv = dense_reference(panel, layer, test)
        print(dataset, name, f"mean_abs={dm:.6g} cov_abs={dc:.6g} total_rel={dv:.6g}", flush=True)
        del test, layer, panel, B
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

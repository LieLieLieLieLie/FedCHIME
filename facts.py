"""Every number that the text of the paper quotes, from the stored results. python facts.py -> outputs/facts.txt"""
import contextlib
import json
import os
import pickle

import numpy as np

import tables
from paths import MOD, RES
from plots import BASE, DS, OURS, boot, main_table, post, rows, selection, table
from suites import ABLATION, RULES, SWEEP

B = [b for b in BASE if b != "FHF"]
r2 = lambda x: np.round(x, 2).tolist()
red = lambda a, b: 100 * (1 - a / b)


def main():
    R = main_table()
    print("selected backbones", selection())
    print("\n== main: average reduction by FedCHIME (%), mean over networks of 1 - ratio of seed means")
    for m in ("MAE", "RMSE", "CRPS", "ES", "R_CRPS"):
        print(m, {b: round(float(np.mean([red(R[(d, OURS)][m].mean(), R[(d, b)][m].mean()) for d in DS])), 2) for b in BASE + ["selected", "selected|local"]})
        best = {d: min(BASE, key=lambda b: R[(d, b)][m].mean()) for d in DS}
        print("   against the best baseline", {d: (best[d], round(float(red(R[(d, OURS)][m].mean(), R[(d, best[d])][m].mean())), 2)) for d in DS})
    for b in BASE + ["selected", "selected|local", OURS]:
        print("coverage", b, r2([100 * R[(d, b)]["R_PICP"].mean() for d in DS]), "R-CE", r2([100 * R[(d, b)]["R_CE"].mean() for d in DS]))
    t = {(k[0], k[1]): v for k, v in table("main").items()}
    print("\n== nine backbones: wins of 45, mean change per network, range over backbones of the mean change")
    for s in ("", "|local"):
        for m in ("MAE", "RMSE", "CRPS", "ES", "R_CRPS", "R_CE"):
            q = np.array([[-red(t[(d, b + "+")][m].mean(), t[(d, b + s)][m].mean()) for d in DS] for b in B])
            w = np.array([[(t[(d, b + "+")][m] < t[(d, b + s)][m]).sum() for d in DS] for b in B])
            print("full against", s or "backbone", m, (q < 0).sum(), (q < 0).sum(0), "net", r2(q.mean(0)), "backbone range", r2([q.mean(1).min(), q.mean(1).max()]), "seed wins of 225:", w.sum())
    for s in ("", "|local", "+"):
        c = np.array([[100 * t[(d, b + s)]["R_PICP"].mean() for d in DS] for b in B])
        print("coverage", s or "backbone", "range over backbones of the average", r2([c.mean(1).min(), c.mean(1).max()]), "per network", r2(c.mean(0)), "all range", r2([c.min(), c.max()]))


def same():
    S = {(k[0], k[2], k[1]): v for k, v in table("same").items()}
    b = boot()
    for v in ("fixed", "selected"):
        print(f"\n== identical forecasts, {v}")
        for n in RULES:
            g = lambda m, f=1: r2([f * S[(d, v, n)][m].mean() for d in DS if m in S[(d, v, n)]])
            print(f"{n:28s} CRPS {g('CRPS')} R {np.round([S[(d, v, n)]['R_CRPS'].mean() for d in DS], 3).tolist()} cov {g('R_PICP', 100)} mean {np.mean(g('R_PICP', 100)):.1f} CE {np.mean(g('R_CE', 100)):.2f}"
                  f" width/raw {np.exp(np.mean([np.log(S[(d, v, n)]['R_W90'].mean() / S[(d, v, 'FedCHIME (raw)')]['R_W90'].mean()) for d in DS])):.3f}")
        for m in ("CRPS", "ES", "ES_h", "R_CRPS", "O_ES", "O_VS", "F_CRPS"):
            for n in RULES:
                if n != OURS and m in S[(DS[0], v, n)]:
                    q = [red(S[(d, v, OURS)][m], S[(d, v, n)][m]) for d in DS]
                    print(f"   {m:7s} reduction against {n:28s}", r2([x.mean() for x in q]), "average", round(float(np.mean(q)), 2), "seed wins", [int((x > 0).sum()) for x in q])
        print("   sub-region coverage", {n: [round(100 * float(np.mean([S[(d, v, n)][f"S{s}_PICP"].mean() for d in DS])), 1) for s in (1, 2, 4, 8)] for n in RULES})
        print("   sub-region CRPS reduction", {n: [round(float(np.mean([red(S[(d, v, OURS)][f"S{s}_CRPS"].mean(), S[(d, v, n)][f"S{s}_CRPS"].mean()) for d in DS])), 2) for s in (1, 2, 4, 8)] for n in RULES})
        print("   fixed region: kept", r2([S[(d, v, OURS)]["F_keep"].mean() for d in DS]), "valid cells", r2([S[(d, v, OURS)]["R_keep"].mean() for d in DS]),
              {n: (r2([100 * S[(d, v, n)]["F_PICP"].mean() for d in DS]), r2([100 * S[(d, v, n)]["F_ref_PICP"].mean() for d in DS])) for n in ("owner-independent", OURS)})
    print("\n== block bootstrap: mean reduction, interval for blocks of 1, 3, 7 days, seed wins")
    for (d, g, a, o, m), r in b.items():
        if g != "backbone":
            print(f"{g:9s} {d:12s} {o:28s} {m:7s} {r['mean']:7.2f} diff {r['diff']:.4g}", *[f"{r[f'ci{k}'][0]:7.2f},{r[f'ci{k}'][1]:6.2f} ({r[f'blocks{k}']})" for k in (1, 3, 7)], "wins", r["wins"])
    for s in ("", "|local"):
        for m in ("CRPS", "R_CRPS", "ES"):
            x = [r for (d, g, a, o, mm), r in b.items() if g == "backbone" and mm == m and o.endswith("|local") == bool(s)]
            print("backbones, against", s or "alone", m, "interval above 0:", sum(r["ci3"][0] > 0 for r in x), "below 0:", sum(r["ci3"][1] < 0 for r in x), "of", len(x), "7-day", sum(r["ci7"][0] > 0 for r in x))


def rest():
    A = {(k[0], k[2]): v for k, v in table("ablation").items()}
    print("\n== ablation: change against Full (%) per network; R-CE; coverage")
    for n in ABLATION:
        print(f"{n:26s}", {m: (r2([-red(A[(d, n)][m].mean(), A[(d, "Full")][m].mean()) for d in DS]), round(float(np.mean([-red(A[(d, n)][m].mean(), A[(d, "Full")][m].mean()) for d in DS])), 2)) for m in ("CRPS", "ES", "R_CRPS")},
              "CE", r2([100 * A[(d, n)]["R_CE"].mean() for d in DS]), round(100 * float(np.mean([A[(d, n)]["R_CE"].mean() for d in DS])), 2), "cov", r2([100 * A[(d, n)]["R_PICP"].mean() for d in DS]), "rank", r2([A[(d, n)]["rank"].mean() for d in DS]))
    ab = [r for r in rows("ablation") if r["variant"] == "Full"]
    print("rho", {d: [r["rho"] for r in ab if r["dataset"] == d] for d in DS}, "\nvol (beta, nu, c)", {d: [r["vol"] for r in ab if r["dataset"] == d] for d in DS})
    print("rank zero without synchronization:", sum(r["rank"] == 0 for r in rows("ablation") if r["variant"] == "w/o synchronization"), "of 25")
    s = {(k[0], k[2]): v for k, v in table("sweep").items()}
    own = {(k[0], k[1]): v for k, v in table("same").items() if k[2] == "selected"}
    print("\n== sweep: R-CRPS relative to independent owners, coverage, change against the default of CRPS, ES, R-CRPS, RMSE")
    for k in SWEEP:
        for q in SWEEP[k]:
            x = lambda m: np.mean([(s[(d, f"{k}={q}")][m] / s[(d, "m=4096")][m] - 1).mean() * 100 for d in DS])
            print(f"{k}={q}", round(100 * float(np.mean([s[(d, f'{k}={q}')]['R_CRPS'].mean() / own[(d, 'owner-independent')]['R_CRPS'][:3].mean() for d in DS])), 1),
                  "cov", round(100 * float(np.mean([s[(d, f'{k}={q}')]['R_PICP'].mean() for d in DS])), 1), [round(float(x(m)), 2) for m in ("CRPS", "ES", "R_CRPS", "RMSE")], "rank", r2([s[(d, f"{k}={q}")]["rank"].mean() for d in DS]))
    print("sketch MiB", {m: round(float(np.mean([(s[(d, f'm={m}')]['D'] * m * 4 / 16 / 2 ** 20).mean() for d in DS])), 3) for m in SWEEP["m"] if m}, "raw", np.mean([own[(d, "MinT (raw)")]["raw_MiB"].mean() for d in DS]))
    c = table("scale")
    print("\n== owners")
    for k, v in sorted(c.items(), key=str):
        print(k, "cov", r2(100 * v["R_PICP"].mean()), "R-CRPS", round(v["R_CRPS"].mean(), 4), "CRPS", round(v["CRPS"].mean(), 4))
    e = {(k[0], k[1]): v for k, v in table("events").items()}
    print("\n== events: Brier score x 100, mean and std; h = 3 and 12")
    for (d, n), v in e.items():
        print(d, n, *[round(100 * v[k].mean(), 3) for k in ("BS", "BS3", "BS12")], "std", round(100 * v["BS"].std(ddof=1), 3), "refs", *[round(100 * v[k].mean(), 2) for k in ("BS_rate", "BS_tod", "base", "base_train")])
    for d in ("METR-LA", "PEMS-BAY", "KnowAir"):
        print("reduction by FedCHIME", d, {n: round(float(red(e[(d, OURS)]["BS"].mean(), e[(d, n)]["BS"].mean())), 2) for q, n in e if q == d and n != OURS})
    print("empty targets", json.load(open(os.path.join(RES, "rescore.json"))))


def theory():
    t = pickle.load(open(os.path.join(MOD, "theory.pkl"), "rb"))
    print("\n== theory: planted shock, frequency above the cutoff (%), overlap")
    A = np.array(t["phase"])
    for m, T in ((1024, 20000), (4096, 20000), (4096, 4000)):
        q = A[(A[:, 0] == m) & (A[:, 1] == T)]
        print(m, T, {k: (round(100 * float((q[q[:, 3] == k, 6] > 0).mean()), 1), round(float(q[q[:, 3] == k, 5].mean()), 2), len(q[q[:, 3] == k])) for k in np.unique(q[:, 3])})
    print("no shock: frequency, mean number, mean ratio of the top eigenvalue to the cutoff")
    for key in dict.fromkeys(r[:3] for r in t["null"]):
        q = [r for r in t["null"] if r[:3] == key]
        print(key, 100 * np.mean([r[3] > 0 for r in q]), np.mean([r[3] for r in q]), round(np.mean([r[4] for r in q]), 3), len(q))
    for n in (16, 4, 2, 1):
        q = np.array([r for r in t["spread"] if r[0] == n])
        print("shock carried by", n, "owners: above", 100 * (q[:, 1] > 0).mean(), "eigenvalue / sqrt(gamma)", q[:, 2].mean().round(2), "overlap", q[:, 3].mean().round(3))
    for k, v in t["shifted"].items():
        print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
    for d in DS:
        for r in t["regional"][d]:
            print("regional", r[0], r[1], r[2], "sum V_k / V", round(r[3], 3), "raw mean, sd", round(r[4], 4), round(r[5], 4), "repaired", round(r[6], 4), round(r[7], 4), "sqrt(2/m)", round((2 / r[2]) ** 0.5, 4))
        print("recover", [(x[1], round(x[3], 3), round(x[4], 3), round(x[5], 4)) for x in t["recover"][d]])


def figures():
    P = {d: post(d) for d in DS}
    print("\n== coverage of 1, 2, 4, 8, 16 merged owners (seed 0)")
    for m in BASE + ["selected", "local", OURS]:
        if m in P[DS[0]]["methods"]:
            print(m, {d: [round(100 * float(np.mean(P[d]["methods"][m]["scale"][s])), 1) for s in (1, 2, 4, 8, 16)] for d in DS}, "99.5% quantile of |z|",
                  round(float(np.mean([np.quantile(np.abs(P[d]["methods"][m]["z"]), 0.995) for d in DS])), 2))
    print("\n== correlations of the owners' errors, longest horizon, seed 0")
    iu, al = np.triu_indices(16, 1), []
    for d in DS:
        r, v, _ = P[d]["methods"][OURS]["corr"]
        al.append((r[iu], v[iu]))
        print(d, "realized", r[iu].mean().round(3), "stated", v[iu].mean().round(3), "r", np.corrcoef(r[iu], v[iu])[0, 1].round(3), "bias", (v - r)[iu].mean().round(3), "slope", np.polyfit(r[iu], v[iu], 1)[0].round(2))
    a, b = (np.concatenate([x[i] for x in al]) for i in (0, 1))
    print("pooled r", np.corrcoef(a, b)[0, 1].round(3))
    p = P["KnowAir"]
    M, bb = p["methods"], p["selected"]
    for n in (bb, "local", OURS):
        if n in M and "case" in M[n]:
            c = M[n]["case"]
            i = np.abs(c["s_obs"] - c["s_mean"]) <= 1.6448536 * c["s_sd"]
            print("case", n, "origin", c["origin"], "h", c["h"], "tau", c["tau"], "regional mean", round(float(c["obs"].mean()), 3), "peak of the curve", c["win"][int(np.argmax(c["s_obs"]))], round(float(np.max(c["s_obs"])), 3),
                  "MAE", round(float(np.abs(c["mean"] - c["obs"]).mean()), 2), "coverage", round(100 * float(i.mean()), 1), "width", round(float((2 * 1.6448536 * c["s_sd"]).mean()), 1), "points", len(i))


def cost():
    print("\n== communication (up, down, raw MiB)", tables.communication())
    c = json.load(open(os.path.join(MOD, "cost.json")))
    for d in c:
        print(d, c[d])
    print({k: round(float(np.mean([c[d][k] for d in c])), 2) for k in c["Solar"]})
    t = {(k[0], k[1]): v for k, v in table("main").items()}
    for b in B:
        print(b, "training upload MiB", round(float(np.mean([t[(d, b)]["train_MiB"].mean() for d in DS])), 1), "s", round(float(np.mean([t[(d, b)]["train_s"].mean() for d in DS])), 1))


if __name__ == "__main__":
    FILE = os.path.join(RES, "facts.txt")
    with open(FILE, "w", encoding="utf8") as f, contextlib.redirect_stdout(f):
        main(), same(), rest(), theory(), figures(), cost()
    print(open(FILE, encoding="utf8").read())

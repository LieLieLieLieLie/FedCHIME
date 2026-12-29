"""All result figures from outputs/models (no training): python plots.py [name ...]"""
import glob
import json
import os
import pickle
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import norm

from paths import FIG, MOD

DS = ["METR-LA", "PEMS-BAY", "KnowAir", "Solar", "Electricity"]
BASE = ["FedAvg", "FedGTP", "FUELS", "MPFedAvg", "FedSTGD", "AutoFed", "FedDis", "SC-FSGL", "Atlas", "FHF"]
OURS = "FedCHIME"
RED, OR, GR, BL, IN, PU, CY, DK = "#FF6666", "#FFAA53", "#50CC55", "#3399FF", "#6666FF", "#9933FF", "#00DDDD", "#4D4D4D"
COL = {OURS: RED, "FedSTGD": OR, "FedGTP": GR, "FHF": BL, "FedDis": IN, "Atlas": PU, "FUELS": CY, "FedAvg": DK,
       "AutoFed": "#B07A3A", "SC-FSGL": "#E58AC9", "MPFedAvg": "#A6A6A6"}
MK = {OURS: "o", "FedSTGD": "s", "FedGTP": "^", "FHF": "D", "FedDis": "v", "Atlas": "P", "FUELS": "X", "FedAvg": "h"}
POS = LinearSegmentedColormap.from_list("p", ["#FFFFFF", "#FF4F4F"])
DIV = LinearSegmentedColormap.from_list("d", ["#007FFF", "#FFFFFF", "#FF4F4F"])
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "Liberation Serif", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 9.5,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.7, "lines.linewidth": 1.3,
    "lines.markersize": 4, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
    "axes.grid": True, "grid.color": "#E3E3E3", "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.pad_inches": 0.02, "axes.unicode_minus": True})
W1, W2 = 3.5, 7.2


def rows(suite, ev="test"):
    """Lines of one suite. Refuses mixed code versions and duplicate keys."""
    out = []
    for f in sorted(glob.glob(os.path.join(MOD, f"{suite}_{ev}_[0-9].jsonl"))):
        out += [json.loads(l) for l in open(f, encoding="utf8")]
    fps = {r["fp"] for r in out}
    keys = [tuple(str(r[k]) for k in ("dataset", "method", "variant", "K", "mode", "seed")) for r in out]
    if not out:
        raise SystemExit(f"no records of the suite {suite} in {MOD}; run pipeline.py first")
    if len(fps) > 1 or len(keys) != len(set(keys)):
        raise SystemExit(f"{suite}: {len(fps)} code versions, {len(keys) - len(set(keys))} duplicate keys")
    from rescore import apply
    return apply(out)                                    # targets without readings are not scored


def table(suite, ev="test"):
    """{(dataset, method, variant, K, mode): {metric: array over seeds}}"""
    d = {}
    for r in sorted(rows(suite, ev), key=lambda r: r["seed"]):
        k = (r["dataset"], r["method"], r["variant"], r["K"], r["mode"])
        for m, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                d.setdefault(k, {}).setdefault(m, []).append(v)
    return {k: {m: np.array(v, float) for m, v in x.items()} for k, x in d.items()}


def selection():
    from suites import selected
    return {d: [selected(d, s) for s in range(5)] for d in DS}


def main_table():
    """Main comparison; FedCHIME and its backbone are those selected by validation loss, per seed."""
    t = {(k[0], k[1]): v for k, v in table("main").items()}
    for d, sel in selection().items():
        for name, suf in ((OURS, "+"), ("selected", ""), ("selected|local", "|local")):
            ks = set.intersection(*[set(t[(d, b + suf)]) for b in sel])
            t[(d, name)] = {m: np.array([t[(d, b + suf)][m][s] for s, b in enumerate(sel)]) for m in ks}
    return t


def boot():
    return {(r["dataset"], r["group"], r["a"], r["b"], r["metric"]): r for r in json.load(open(os.path.join(MOD, "bootstrap.json")))}


def post(ds):
    return pickle.load(open(os.path.join(MOD, f"post_{ds}.pkl"), "rb"))


def letter(axes, dx=-0.02, dy=1.03):
    for a, c in zip(np.ravel(axes), "abcdefghijkl"):
        a.text(dx, dy, f"({c})", transform=a.transAxes, ha="right", va="bottom", fontsize=9.5, fontweight="bold")


def save(fig, name):
    assert name.startswith("fig_")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)


# ---------------------------------------------------------------- figures
CMP = [("owner-independent", "Backbone alone", BL, "s"), ("local", "Local correction", OR, "^"),
       ("local + common correlation", "Local + common correlation", GR, "D"), ("MinT (raw)", "MinT (raw residuals)", PU, "P")]


def fig_gain():
    """Paired reductions per network with block-bootstrap intervals, identical backbone on both sides."""
    b = boot()
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.75), sharey=True)
    for a, (g, m, t) in zip(ax, [("fixed", "CRPS", "CRPS, FedAvg"), ("fixed", "R_CRPS", "R-CRPS, FedAvg"),
                                 ("selected", "CRPS", "CRPS, selected"), ("selected", "R_CRPS", "R-CRPS, selected")]):
        cmp_ = [c for c in CMP if m != "CRPS" or c[0] != "local + common correlation"]
        for i, d in enumerate(DS):
            for j, (k, lab, c, mk) in enumerate(cmp_):
                r = b[(d, g, OURS, k, m)]
                y = i + (j - (len(cmp_) - 1) / 2) * 0.2
                a.plot(r["ci3"], [y, y], color=c, lw=1.2)
                a.plot(r["mean"], y, marker=mk, color=c, ms=4.5, mec="k", mew=0.4, lw=0)
        a.axvline(0, color="k", ls="--", lw=0.8), a.set_title(t, pad=3)
        a.set_xlabel(r"Reduction (%) $\uparrow$"), a.set_yticks(range(5), DS), a.set_ylim(4.55, -0.55), a.grid(axis="y", visible=False)
        for i in range(4):
            a.axhline(i + 0.5, color="#E3E3E3", lw=0.5)
    fig.tight_layout(w_pad=0.5, rect=(0, 0, 1, 0.92))
    fig.legend([Line2D([], [], color=c, marker=mk, mec="k", mew=0.4, lw=1.2) for _, _, c, mk in CMP], [l for _, l, _, _ in CMP], ncol=4, loc="upper center")
    letter(ax, dx=0.0)
    save(fig, "fig_gain")


def fig_calibration():
    """Regional calibration of all methods."""
    P = {d: post(d) for d in DS}
    show = [m for m in BASE if m not in ("MPFedAvg", "AutoFed", "SC-FSGL")] + [OURS]
    fig, ax = plt.subplots(2, 4, figsize=(W2, 3.75))
    S = [1, 2, 4, 8, 16]
    for a, d in zip(ax.flat, DS):
        for m in show:
            c = [np.array(P[d]["methods"][m]["scale"][s]) * 100 for s in S]
            a.plot(range(5), [x.mean() for x in c], marker=MK[m], color=COL[m], zorder=5 if m == OURS else 3, lw=1.8 if m == OURS else 1.1)
            if m in (OURS, "FedSTGD", "FHF"):
                a.fill_between(range(5), [np.quantile(x, 0.1) for x in c], [np.quantile(x, 0.9) for x in c], color=COL[m], alpha=0.18, lw=0)
        a.axhline(90, color="k", ls="--", lw=0.8)
        a.set_xticks(range(5), S), a.set_xlabel("Merged owners"), a.set_title(d, pad=3), a.set_ylim(None, 101)
    ax[0, 0].set_ylabel("Regional coverage (%)"), ax[1, 0].set_ylabel("Regional coverage (%)")
    q, a = np.linspace(0.05, 0.99, 40), ax[1, 1]
    for m in show:
        cov = np.mean([[np.mean(np.abs(P[d]["methods"][m]["z"]) <= norm.ppf(0.5 + p / 2)) for p in q] for d in DS], 0)
        a.plot(q * 100, cov * 100, color=COL[m], lw=1.8 if m == OURS else 1.1, zorder=5 if m == OURS else 3)
    a.plot([5, 99], [5, 99], "k--", lw=0.8), a.set_xlabel("Nominal level (%)"), a.set_title("All data sets", pad=3)
    a, p = ax[1, 2], np.linspace(0.02, 0.995, 60)
    for m in show:
        a.plot(norm.ppf(0.5 + p / 2), np.mean([np.quantile(np.abs(P[d]["methods"][m]["z"]), p) for d in DS], 0), color=COL[m],
               lw=1.8 if m == OURS else 1.1, zorder=5 if m == OURS else 3)
    a.plot([0, 2.9], [0, 2.9], "k--", lw=0.8), a.set_ylim(0, 7.6), a.set_yticks([0, 2, 4, 6])
    a.set_xlabel("Gaussian quantile of |z|"), a.set_ylabel("Observed quantile"), a.set_title("All data sets", pad=3)
    a = ax[1, 3]
    for m in show:
        c = np.array([P[d]["methods"][m]["rcov_h"] * 100 for d in DS])
        a.plot(range(1, 13), c.mean(0), color=COL[m], marker=MK[m], markevery=2, lw=1.8 if m == OURS else 1.1, zorder=5 if m == OURS else 3)
    a.axhline(90, color="k", ls="--", lw=0.8), a.set_xticks([1, 4, 8, 12]), a.set_xlabel("Horizon (steps)"), a.set_title("All data sets", pad=3)
    fig.tight_layout(h_pad=0.9, w_pad=0.9, rect=(0, 0, 1, 0.94))
    letter(ax)
    h = [Line2D([], [], color=COL[m], marker=MK[m], lw=1.8 if m == OURS else 1.1) for m in [OURS] + show[:-1]]
    fig.legend(h, [OURS] + show[:-1], ncol=8, loc="upper center", columnspacing=1.2, handlelength=1.8)
    save(fig, "fig_calibration")


METRIC = [("MAE", "MAE"), ("RMSE", "RMSE"), ("CRPS", "CRPS"), ("ES", "ES"), ("R_CRPS", "R-CRPS"), ("R_CE", "R-CE")]


def fig_plugin():
    """Every backbone alone, with the local correction and with the fusion layer."""
    t = {(k[0], k[1]): v for k, v in table("main").items()}
    B = [b for b in BASE if b != "FHF"]
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.55), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    Z = np.array([[np.mean([(t[(d, b + "+")][m].mean() / t[(d, b)][m].mean() - 1) * 100 for d in DS]) for m, _ in METRIC] for b in B])
    a, lim = ax[0], 20                                                   # stronger changes share the end colour
    im = a.imshow(Z, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            a.text(j, i, f"{Z[i, j]:+.1f}", ha="center", va="center", fontsize=8, color="white" if abs(Z[i, j]) > 0.75 * lim else "black")
    a.set_xticks(range(len(METRIC)), [n + r" $\downarrow$" for _, n in METRIC], rotation=30, ha="right", rotation_mode="anchor")
    a.set_yticks(range(len(B)), B), a.grid(False), a.tick_params(length=0)
    cb = fig.colorbar(im, ax=a, pad=0.02, fraction=0.05, extend="both")
    cb.set_label("Change (%)", labelpad=1), cb.outline.set_linewidth(0.5)
    y = np.arange(len(B))
    for a, f, lab in ((ax[1], lambda d, b, s: t[(d, b + s)]["R_PICP"] * 100, "Regional coverage (%)"),
                      (ax[2], lambda d, b, s: t[(d, b + s)]["R_CRPS"] / t[(d, b)]["R_CRPS"].mean() * 100, r"R-CRPS / backbone (%) $\downarrow$")):
        X = {s: np.array([[f(d, b, s) for d in DS] for b in B]).mean(1) for s in ("", "|local", "+")}
        for s, c, mk, l in (("", BL, "s", "Backbone alone"), ("|local", OR, "^", "+ local correction"), ("+", RED, "o", "+ fusion layer")):
            if a is ax[2] and s == "":
                a.axvline(100, color=BL, lw=1.2)
                continue
            a.errorbar(X[s].mean(1), y, xerr=X[s].std(1, ddof=1), fmt=mk, color=c, ms=4.5, capsize=2, lw=0.9, label=l)
        a.set_yticks(y, B if a is ax[1] else []), a.invert_yaxis(), a.set_xlabel(lab)
    ax[1].axvline(90, color="k", ls="--", lw=0.8)
    h, l = ax[1].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.91))
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.70, 1.03), columnspacing=1)
    letter(ax)
    save(fig, "fig_plugin")


RULES = [("sensor-independent", "Indep. sensors", DK, "h"), ("owner-independent", "Indep. owners", BL, "s"), ("intersection bound", "Intersection", CY, "v"),
         ("local", "Local correction", OR, "^"), ("local + regional scale", "Local + scale", "#B07A3A", "X"),
         ("local + common correlation", "Local + correlation", GR, "D"), ("MinT (raw)", "MinT (raw)", PU, "P"),
         ("FedCHIME (raw)", "FedCHIME (raw)", IN, "*"), (OURS, "FedCHIME", RED, "o")]


def fig_rules():
    """Fusion rules on identical forecasts, sub-regions that were not calibrated, and the price of the sketch."""
    r = {(k[0], k[1]): v for k, v in table("same").items() if k[2] == "selected"}
    s = {(k[0], k[2]): v for k, v in table("sweep").items()}
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.75))
    a = ax[0]
    for k, lab, c, mk in RULES:
        x = np.array([r[(d, k)]["R_W90"] / r[(d, "FedCHIME (raw)")]["R_W90"] for d in DS]).mean(1)
        y = np.array([r[(d, k)]["R_PICP"] for d in DS]).mean(1) * 100
        a.scatter(x, y, s=11, color=c, alpha=0.45, marker=mk, lw=0)
        a.plot(np.exp(np.log(x).mean()), y.mean(), mk, color=c, ms=8 if mk == "*" else 6.5, mec="k", mew=0.5, label=lab, zorder=5)
    a.axhline(90, color="k", ls="--", lw=0.8)
    a.set_xscale("log"), a.set_xticks([0.3, 0.5, 1, 2, 3], ["0.3", "0.5", "1", "2", "3"]), a.minorticks_off()
    a.set_xlabel("Relative width of regional interval " + r"$\downarrow$"), a.set_ylabel("Regional coverage (%)")
    a = ax[1]
    for k, lab, c, mk in RULES[1:]:
        y = np.array([[r[(d, k)][f"S{q}_PICP"].mean() for d in DS] for q in (1, 2, 4, 8)] + [[r[(d, k)]["R_PICP"].mean() for d in DS]]).mean(1) * 100
        a.plot(range(5), y, marker=mk, color=c, lw=1.8 if k == OURS else 1.1, zorder=5 if k == OURS else 3)
    a.axhline(90, color="k", ls="--", lw=0.8), a.set_xticks(range(5), [1, 2, 4, 8, 16])
    a.set_xlabel("Merged owners"), a.set_ylabel("Coverage (%)")
    a, ms = ax[2], [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    X = np.array([[(s[(d, f"m={m}")]["D"] * m * 4 / 16 / 2 ** 20).mean() for m in ms] for d in DS]).mean(0)
    for m, n, c, mk in (("R_CRPS", "R-CRPS", RED, "o"), ("ES", "ES", BL, "s"), ("RMSE", "RMSE", GR, "^")):
        Y = np.array([[(s[(d, f"m={q}")][m] / s[(d, "m=None")][m] - 1) * 100 for q in ms] for d in DS]).mean(0)
        a.plot(X, Y.mean(1), marker=mk, color=c, label=n)
        a.fill_between(X, Y.mean(1) - Y.std(1, ddof=1), Y.mean(1) + Y.std(1, ddof=1), color=c, alpha=0.18, lw=0)
    raw = np.mean([r[(d, "MinT (raw)")]["raw_MiB"].mean() for d in DS])
    a.axvline(raw, color="k", ls=":", lw=1), a.text(raw * 0.86, 0.97, "raw residuals", rotation=90, ha="right", va="top", fontsize=8.5, transform=a.get_xaxis_transform())
    a.axhline(0, color="k", ls="--", lw=0.8), a.set_xscale("log")
    a.set_xlabel("One sketch per owner (MiB) " + r"$\downarrow$"), a.set_ylabel("Loss vs. raw residuals (%) " + r"$\downarrow$")
    a.legend(loc="center right", handlelength=1.5, bbox_to_anchor=(0.9, 0.62))
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.83))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=5, loc="upper center", columnspacing=1.1, handletextpad=0.2)
    letter(ax)
    save(fig, "fig_rules")


def fig_knowair():
    """Case study: spatial fields of a pollution episode and the regional mean, indexed by the target time."""
    p = post("KnowAir")
    c, M, BB = p["coords"], p["methods"], p["selected"]
    A, B = M[BB]["case"], M[OURS]["case"]
    assert A["tau"] == B["tau"] == A["origin"] + A["h"] == B["origin"] + B["h"] and np.array_equal(A["win"], B["win"])
    fig = plt.figure(figsize=(W2, 4.3))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1], hspace=0.36, wspace=0.14)
    ax = [fig.add_subplot(gs[0, i]) for i in range(4)]
    vmax = np.quantile(A["obs"], 0.99)
    e1, e2 = A["mean"] - A["obs"], B["mean"] - B["obs"]
    lim = np.quantile(np.abs(np.r_[e1, e2]), 0.97)
    F = [(A["obs"], POS, dict(vmin=0, vmax=vmax), "Observed"), (B["mean"], POS, dict(vmin=0, vmax=vmax), "FedCHIME forecast"),
         (e1, DIV, dict(vmin=-lim, vmax=lim), f"Error of {BB}"), (e2, DIV, dict(vmin=-lim, vmax=lim), "Error of FedCHIME")]
    for i, (v, cm, kw, tt) in enumerate(F):
        s = ax[i].scatter(c[:, 0], c[:, 1], c=v, cmap=cm, s=13, edgecolors="#555555", linewidths=0.25, **kw)
        ax[i].set_title(tt, pad=3), ax[i].set_xlabel("Longitude (°E)", labelpad=1)
        ax[i].set_yticks([30, 35, 40], None if i == 0 else []), ax[i].set_xticks([105, 110, 115, 120]), ax[i].set_ylim(26.5, 42.5)
        if i >= 2:
            ax[i].text(0.03, 0.03, f"MAE {np.abs(v).mean():.1f}", transform=ax[i].transAxes, fontsize=8.5)
        cb = fig.colorbar(s, ax=ax[i], orientation="horizontal", pad=0.27, fraction=0.05, aspect=20)
        cb.ax.tick_params(labelsize=8, length=2), cb.outline.set_linewidth(0.4)
        cb.set_label(r"$\mu$g m$^{-3}$", labelpad=1, fontsize=8.5)
    ax[0].set_ylabel("Latitude (°N)")
    a = fig.add_subplot(gs[1, :3])
    day, y = (A["win"] - A["win"][0]) / 8, A["s_obs"]
    for m, q, col, z in ((BB, A, COL[BB], 2), (OURS, B, RED, 1)):
        a.fill_between(day, q["s_mean"] - 1.645 * q["s_sd"], q["s_mean"] + 1.645 * q["s_sd"], color=col, alpha=0.45 if m != OURS else 0.28, lw=0, zorder=z,
                       label=f"{m}, 90% interval")
        a.plot(day, q["s_mean"], color=col, lw=0.9, zorder=3)
    a.plot(day, y, color="k", lw=1.2, label="Observed", zorder=4)
    d0 = (A["tau"] - A["win"][0]) / 8
    a.axvline(d0, color=DK, ls=":", lw=1), a.text(d0 + 0.15, a.get_ylim()[1] * 0.97, "maps above", fontsize=8.5, va="top")
    a.set_xlabel("Target time (days)"), a.set_ylabel("Mean PM$_{2.5}$, 184 cities\n(" + r"$\mu$g m$^{-3}$)"), a.set_xlim(0, day[-1])
    a.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.17), columnspacing=1, handlelength=1.4, borderaxespad=0)
    b = fig.add_subplot(gs[1, 3])
    for m in ("FedAvg", "FedGTP", "FedSTGD", "FHF", OURS):
        x = np.sort(np.abs(M[m]["z6"]))
        b.plot(x, np.arange(1, len(x) + 1) / len(x) * 100, color=COL[m], lw=1.8 if m == OURS else 1.1, label=m)
    g = np.linspace(0, 6, 100)
    b.plot(g, (2 * norm.cdf(g) - 1) * 100, "k--", lw=0.8)
    b.set_xlim(0, 6), b.set_xlabel("|regional z-score|"), b.set_ylabel("ECDF (%)", labelpad=1), b.yaxis.tick_right(), b.yaxis.set_label_position("right")
    b.legend(loc="lower right", handlelength=1.1, fontsize=8, labelspacing=0.2, borderaxespad=0.1)
    letter(ax + [a, b], dx=0.0)
    save(fig, "fig_knowair")


def fig_dependence():
    """Owner-level error dependence: realized and stated."""
    fig, ax = plt.subplots(1, 4, figsize=(W2, 2.05), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]), layout="constrained")
    R, V, _ = post("Solar")["methods"][OURS]["corr"]
    K = len(R)
    o = np.argsort(np.linalg.eigh(R)[1][:, -1])
    for a, Z, t in ((ax[0], R, "Realized"), (ax[1], np.eye(K), "Block law"), (ax[2], V, "FedCHIME")):
        im = a.imshow(Z[np.ix_(o, o)], cmap=DIV, vmin=-1, vmax=1)
        a.set_title(t, pad=3), a.grid(False), a.set_xticks([0, 5, 10, 15], [1, 6, 11, 16])
        a.set_yticks([0, 5, 10, 15], [1, 6, 11, 16]), a.set_xlabel("Owner", labelpad=1)
    ax[0].set_ylabel("Owner")
    for a in ax[1:3]:
        a.set_yticklabels([])
    cb = fig.colorbar(im, ax=list(ax[:3]), fraction=0.03, pad=0.01, shrink=0.85)
    cb.set_label("Error correlation", labelpad=0), cb.outline.set_linewidth(0.4)
    a, iu, lo, hi = ax[3], np.triu_indices(K, 1), 0, 0
    for d, c, mk in zip(DS, (RED, OR, GR, BL, PU), "osD^v"):
        r, v, _ = post(d)["methods"][OURS]["corr"]
        a.scatter(r[iu], v[iu], s=6, color=c, alpha=0.6, marker=mk, lw=0, label=f"{d} ({np.corrcoef(r[iu], v[iu])[0, 1]:.2f})")
        lo, hi = min(lo, r[iu].min(), v[iu].min()), max(hi, r[iu].max(), v[iu].max())
    a.plot([lo, hi], [lo, hi], "k--", lw=0.8), a.axhline(0, color=DK, lw=0.8, ls=":")
    a.set_xlabel("Realized correlation", labelpad=1), a.set_ylabel("Stated correlation", labelpad=0), a.set_ylim(lo - 0.05, hi + 0.42)
    a.legend(loc="upper left", fontsize=7.4, handletextpad=0, labelspacing=0.12, borderaxespad=0.1, markerscale=1.6)
    letter(ax, dx=0.0)
    save(fig, "fig_dependence")


def fig_theory():
    """Numerical checks of the theory and of its limits."""
    t = pickle.load(open(os.path.join(MOD, "theory.pkl"), "rb"))
    fig, ax = plt.subplots(2, 3, figsize=(W2, 3.9))
    A = np.array(t["phase"])
    for (m, T), c, mk in zip(((1024, 20000), (4096, 20000), (4096, 4000)), (BL, OR, RED), "s^o"):
        q = A[(A[:, 0] == m) & (A[:, 1] == T)]
        g, mult = q[0, 2], np.unique(q[:, 3])
        x = np.linspace(0.01, 4, 300)
        l = x * np.sqrt(g)
        for a, j, s in ((ax[0, 0], 4, np.sqrt(g)), (ax[0, 1], 5, 1)):
            y = [q[q[:, 3] == k, j] / s for k in mult]
            a.errorbar(mult, [v.mean() for v in y], yerr=[v.std(ddof=1) for v in y], fmt=mk, color=c, ms=3.5, lw=0.8, capsize=1.5,
                       label=f"$m$={m}, $T$={T}")
            f = np.where(x > 1, l + g + g / l, 2 * np.sqrt(g) + g) / np.sqrt(g) if j == 4 else np.where(x > 1, (1 - 1 / x ** 2) / (1 + g / l), 0)
            a.plot(x, f, color=c, lw=1)
        ax[0, 2].plot(mult, [100 * np.mean(q[q[:, 3] == k, 6] > 0) for k in mult], marker=mk, color=c)
    for a, l in ((ax[0, 0], r"Top eigenvalue / $\sqrt{\gamma}$"), (ax[0, 1], r"$\langle \hat v, v\rangle^2$"), (ax[0, 2], "Above the cutoff (%)")):
        a.axvline(1, color="k", ls="--", lw=0.8), a.set_xlabel(r"Shock strength $\lambda/\sqrt{\gamma}$"), a.set_ylabel(l, labelpad=1)
    ax[0, 0].legend(loc="upper left", handletextpad=0.1, borderaxespad=0.1, fontsize=8)
    a = ax[1, 0]
    tags = [("gaussian", "White", DK), ("whitened", "Whitened", BL), ("truncated", "Truncated", OR), ("unequal", "Unequal", GR), ("autocorrelated", "Autocorr.", PU)]
    conf = [(1024, 20000), (4096, 20000), (8192, 8192), (4096, 4000)]
    for j, (k, lab, c) in enumerate(tags):
        y = [100 * np.mean([r[3] > 0 for r in t["null"] if r[:3] == (m, T, k)]) for m, T in conf]
        a.bar(np.arange(4) + (j - 2) * 0.16, y, 0.15, color=c, label=lab)
    a.set_xticks(range(4), [f"{m}\n{T}" for m, T in conf]), a.set_xlabel("$m$ (upper), $T$ (lower)", labelpad=1)
    a.set_ylabel("Any direction, no shock (%)", labelpad=1), a.set_ylim(0, 105)
    a.legend(loc="upper left", fontsize=7.8, handlelength=0.9, labelspacing=0.15, borderaxespad=0.2)
    a, ms = ax[1, 1], np.array([64, 256, 1024, 4096])
    for d, c, mk in zip(DS, (RED, OR, GR, BL, PU), "osD^v"):
        r = [x for x in t["regional"][d] if x[1] == "total"]
        a.plot(ms, [x[5] for x in r], marker=mk, color=c, lw=0, label=d)
        a.plot(ms, [x[7] for x in r], marker=mk, color=c, lw=0, mfc="none")
    a.plot(ms, np.sqrt(2 / ms), "k--", lw=0.9)
    a.set_xscale("log", base=2), a.set_yscale("log"), a.set_xticks(ms, ms), a.set_xlabel("Sketch width $m$"), a.set_ylabel(r"Rel. std. of $\hat V$", labelpad=0)
    a.legend(loc="lower left", fontsize=7.8, handletextpad=0.1, labelspacing=0.15, borderaxespad=0.1)
    a = ax[1, 2]
    for d in DS:
        for m, v in post(d)["methods"].items():
            if m == "local":
                continue
            z = v["z"]
            a.scatter(-np.log(np.mean(z ** 2)), np.mean(np.abs(z) <= 1.6448536) * 100, s=16 if m == OURS else 9, color=COL[m], zorder=5 if m == OURS else 3,
                      marker="o", lw=0.4 if m == OURS else 0, edgecolors="k")
    x = np.linspace(-3, 1.2, 200)
    a.plot(x, (2 * norm.cdf(1.6448536 * np.exp(x / 2)) - 1) * 100, "k--", lw=0.9)
    a.axhline(90, color=DK, ls=":", lw=0.8), a.set_xlabel(r"$-\log\,\mathrm{mean}(z^2)$"), a.set_ylabel("Regional coverage (%)", labelpad=0)
    a.legend([Line2D([], [], marker="o", color=RED, lw=0, mec="k", mew=0.4), Line2D([], [], marker="o", color=DK, lw=0, ms=3), Line2D([], [], color="k", ls="--", lw=0.9)],
             [OURS, "Baselines", "One Gaussian"], loc="lower right", handletextpad=0.2, borderaxespad=0.1, fontsize=8)
    fig.tight_layout(w_pad=0.5, h_pad=0.8)
    letter(ax, dx=0.0)
    save(fig, "fig_theory")


def fig_robust():
    """Deployment conditions and design choices."""
    s = {(k[0], k[2]): v for k, v in table("sweep").items()}
    r = {(k[0], k[1]): v for k, v in table("same").items() if k[2] == "selected"}
    from suites import DEFAULT, SWEEP
    J = [("m", "Sketch width $m$"), ("noise", "Std. of added noise"), ("miss", "Missing events (%)"), ("shift", "Late clocks (%)"),
         ("part", "Participating owners (%)"), ("energy", r"Energy share $\kappa$"), ("rmax", r"Rank limit $r_{\max}$")]
    fig, ax = plt.subplots(2, 4, figsize=(W2, 3.55))
    rel = lambda d, k: s[(d, k)]["R_CRPS"] / r[(d, "owner-independent")]["R_CRPS"][:3].mean() * 100
    D = {k: (np.array([[rel(d, f"{k}={q}") for q in SWEEP[k] if q is not None] for d in DS]).mean(0),
             np.array([[s[(d, f"{k}={q}")]["R_PICP"] * 100 for q in SWEEP[k] if q is not None] for d in DS]).mean(0)) for k, _ in J}
    top = max(v[0].mean(1).max() for v in D.values()) + 3
    low = min(v[0].mean(1).min() for v in D.values()) - 4
    c0 = min(v[1].mean(1).min() for v in D.values()) - 5
    for a, (k, lab) in zip(ax.flat, J):
        v = [x for x in SWEEP[k] if x is not None]
        x, b, (crps, cov) = np.arange(len(v)), a.twinx(), D[k]
        a.plot(x, crps.mean(1), color=RED, marker="o"), a.fill_between(x, crps.mean(1) - crps.std(1, ddof=1), crps.mean(1) + crps.std(1, ddof=1), color=RED, alpha=0.2, lw=0)
        b.plot(x, cov.mean(1), color=BL, marker="s", ls="--"), b.fill_between(x, cov.mean(1) - cov.std(1, ddof=1), cov.mean(1) + cov.std(1, ddof=1), color=BL, alpha=0.18, lw=0)
        pc = k in ("miss", "shift", "part")
        a.set_xticks(x[::2] if len(v) > 6 else x, [f"{q * 100:g}" if pc else f"{q:g}" for q in (v[::2] if len(v) > 6 else v)])
        a.set_xlabel(lab), a.set_ylim(low, top), b.set_ylim(c0, 100), b.grid(False)
        yt = [q for q in (50, 60, 70, 80, 90) if q > c0]
        b.set_yticks(yt, yt if a in (ax[0, 3], ax[1, 2]) else [])
        if a not in (ax[0, 0], ax[1, 0]):
            a.set_yticklabels([])
        if a is ax[0, 3]:
            b.set_ylabel("Regional coverage (%)", color=BL, labelpad=1)
        a.axhline(100, color="k", ls=":", lw=0.8)
        a.axvline(v.index(DEFAULT[k]), color="#BBBBBB", lw=3.5, alpha=0.5, zorder=0)
    for a in ax[:, 0]:
        a.set_ylabel("Regional CRPS (%) " + r"$\downarrow$", color=RED, labelpad=1)
    a, t = ax[1, 3], table("scale")
    Dn = sorted({k[0] for k in t}, key=DS.index)
    for i, (K, mode) in enumerate([(4, "geo"), (8, "geo"), (16, "geo"), (32, "geo"), (16, "random")]):
        for j, (m, c) in enumerate((("backbone", OR), (OURS, RED))):
            y = np.array([t[(d, m, "", K, mode)]["R_PICP"] * 100 for d in Dn]).mean(0)
            a.bar(i + (j - 0.5) * 0.38, y.mean(), 0.36, color=c, yerr=y.std(ddof=1), error_kw=dict(lw=0.8), capsize=1.5, label=m.replace("backbone", "Backbone") if i == 0 else None)
    a.axhline(90, color="k", ls="--", lw=0.8), a.set_ylim(40, 112), a.set_yticks([40, 60, 80, 90])
    a.set_xticks(range(5), ["4", "8", "16", "32", "16r"]), a.set_xlabel("Number of owners $K$")
    a.legend(loc="upper center", ncol=2, fontsize=8, handlelength=0.8, columnspacing=0.5, handletextpad=0.3, borderaxespad=0.1)
    a.yaxis.tick_right(), a.yaxis.set_label_position("right"), a.set_ylabel("Regional coverage (%)", labelpad=1)
    fig.tight_layout(h_pad=0.7, w_pad=0.35)
    letter(ax, dx=0.02)
    save(fig, "fig_robust")


ALL = {k: v for k, v in globals().items() if k.startswith("fig_")}
if __name__ == "__main__":
    bad = []
    for n in sys.argv[1:] or ALL:
        try:
            ALL[n]()
        except Exception as e:
            import traceback
            bad.append(n)
            print("FAILED", n, repr(e))
            traceback.print_exc()
    sys.exit(len(bad))

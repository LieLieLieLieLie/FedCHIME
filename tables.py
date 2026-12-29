"""LaTeX and CSV tables from outputs/models. Best value bold, second best underlined (ranked at full precision
after rounding to the printed digits, so printed ties share a mark)."""
import csv
import json
import os
import pickle

import numpy as np

from paths import MOD, RES, TAB
from plots import BASE, DS, OURS, main_table, rows, selection, table
from suites import ABLATION, DEFAULT, RULES, SWEEP

CITE = {"FedAvg": "mcmahan2017fedavg", "FedGTP": "yang2024fedgtp", "FUELS": "liu2025fuels", "MPFedAvg": "banik2025graphagg",
        "FedSTGD": "wang2026fedstgd", "AutoFed": "zhao2025autofed", "FedDis": "zhou2026feddis", "SC-FSGL": "liu2026scfsgl",
        "Atlas": "liu2026atlas", "FHF": "zhao2026fhf"}
LAB = {"MAE": "MAE", "RMSE": "RMSE", "CRPS": "CRPS", "ES": "ES", "R_CRPS": "R-CRPS", "R_CE": "R-CE"}
MB = 4 / 2 ** 20


def fmt(v, ds, m):
    if m == "R_CE":
        return f"{100 * v:.1f}"
    if m == "ES":
        return f"{100 * v:.2f}"
    if ds == "Electricity":
        return f"{v:.0f}" if m == "RMSE" else f"{v:.1f}"
    return f"{v:.2f}" if ds == "KnowAir" and m != "R_CRPS" else f"{v:.3f}"


def mark(v):
    """Printed values -> best bold, second best underlined (lower is better)."""
    u = sorted({float(x) for x in v if x != "--"})
    return [x if x == "--" else rf"\textbf{{{x}}}" if float(x) == u[0] else rf"\underline{{{x}}}" if len(u) > 1 and float(x) == u[1] else x for x in v]


def save_tex(name, lines):
    with open(os.path.join(TAB, name + ".tex"), "w", encoding="utf8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def save_csv(name, head, body):
    with open(os.path.join(TAB, name + ".csv"), "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows([head] + body)


def head(ms, first, n=5):
    k = len(ms)
    return [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "c" * (n * k) + "@{}}", r"\toprule",
            " & " + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{d}}}" for d in DS) + r" \\",
            " ".join(rf"\cmidrule(lr){{{2 + i * k}-{1 + (i + 1) * k}}}" for i in range(n)),
            first + " & " + " & ".join([LAB[m] + r"$\downarrow$" for m in ms] * n) + r" \\", r"\midrule"]


def body(R, names, ms, label):
    """R[(ds, name)][metric] -> arrays over seeds."""
    c = {(d, m): mark([fmt(R[(d, n)][m].mean(), d, m) if m in R[(d, n)] else "--" for n in names]) for d in DS for m in ms}
    return [label(n) + " & " + " & ".join(c[(d, m)][i] for d in DS for m in ms) + r" \\" for i, n in enumerate(names)]


def dump(name, R, names, ms):
    save_csv(name, ["dataset", "method"] + [f"{m}_{s}" for m in ms for s in ("mean", "std")] + ["seeds"],
             [[d, n] + [f"{v:.6g}" for m in ms for v in ((R[(d, n)][m].mean(), R[(d, n)][m].std(ddof=1)) if m in R[(d, n)] else (np.nan, np.nan))] + [len(R[(d, n)]["CRPS"])]
              for d in DS for n in names])


def comparison():
    R = main_table()
    names = BASE + ["selected", OURS]
    lab = lambda n: rf"\textbf{{{n}}}" if n == OURS else "Selected backbone" if n == "selected" else f"{n} \\citep{{{CITE[n]}}}"
    for name, ms in (("tab_sensor", ["MAE", "RMSE", "CRPS"]), ("tab_joint", ["ES", "R_CRPS", "R_CE"])):
        b = body(R, names, ms, lab)
        save_tex(name, head(ms, "Method") + b[:-2] + [r"\midrule"] + b[-2:] + [r"\bottomrule", r"\end{tabular*}"])
        dump(name, R, names, ms + (["R_PICP"] if ms[0] == "ES" else []))
    out = []
    for ms in (["MAE", "RMSE", "CRPS"], ["ES", "R_CRPS", "R_CE"]):
        h = head(ms, "Method")
        out += h if not out else [r"\midrule"] + h[4:]
        out += [(lab(n) if n not in CITE else n) + " & " + " & ".join(fmt(R[(d, n)][m].std(ddof=1), d, m) for d in DS for m in ms) + r" \\" for n in names]
    save_tex("tab_std", out + [r"\bottomrule", r"\end{tabular*}"])


RLAB = {"sensor-independent": "Independent sensors", "owner-independent": "Backbone alone (independent owners)", "intersection bound": "Intersection bound",
        "local": "Local correction", "local + regional scale": "Local + regional scale", "local + common correlation": "Local + common correlation",
        "MinT (raw)": "MinT, raw residuals", "FedCHIME (raw)": "FedCHIME, raw residuals", OURS: r"\textbf{FedCHIME}"}


def same():
    t = table("same")
    names, ms = [n for n in RULES if n != "sensor-independent"], ["CRPS", "R_CRPS", "R_CE"]
    out = []
    for v, title in (("fixed", "(a) The same FedAvg backbone on all networks"), ("selected", "(b) Backbone with the lowest validation loss")):
        R = {(k[0], k[1]): x for k, x in t.items() if k[2] == v}
        h = head(ms, "Law on identical forecasts")
        out += (h if not out else [r"\midrule"]) + [rf"\multicolumn{{16}}{{@{{}}l}}{{\emph{{{title}}}}} \\"] + body(R, names, ms, lambda n: RLAB[n])
        dump(f"tab_same_{v}", R, list(RULES), ["MAE", "RMSE", "CRPS", "ES", "ES_h", "R_CRPS", "R_CE", "R_PICP", "R_W90", "O_ES", "O_VS", "F_CRPS", "F_PICP", "F_keep", "F_ref", "F_ref_PICP"]
             + [f"S{s}_{m}" for s in (1, 2, 4, 8) for m in ("CRPS", "PICP")])
    save_tex("tab_same", out + [r"\bottomrule", r"\end{tabular*}"])


ALAB = {"static common scale": "Static common scale ($\\beta=0$)", "unit common scale": "Unit common scale ($v_t=1$)", "diagonal private law": "Diagonal private law",
        "in-sample calibration": "In-sample calibration", "Full": r"\textbf{Full}"}


def ablation():
    A = {(k[0], k[2]): v for k, v in table("ablation").items()}
    same_ = all(np.allclose(A[(d, "w/o synchronization")][m], A[(d, "w/o common shocks")][m], rtol=1e-6) for d in DS for m in ("CRPS", "ES", "R_CRPS"))
    print("w/o synchronization identical to w/o common shocks:", same_)
    names = [n for n in ABLATION if not (same_ and n == "w/o common shocks")]
    cols = [mark([fmt(A[(d, n)][m].mean(), d, m) for n in names]) for d in DS for m in ("CRPS", "R_CRPS")]
    rel = {m: [np.mean([A[(d, n)][m].mean() / A[(d, "Full")][m].mean() - 1 for d in DS]) * 100 for n in names] for m in ("CRPS", "ES", "R_CRPS")}
    sign = lambda c: c.replace("+0.00", "0.00").replace("-0.00", "0.00").replace("-", "$-$").replace("+", "$+$")
    for m in rel:
        cols.append([sign(c) for c in mark([f"{x:+.2f}" for x in rel[m]])])
    cols.append(mark([f"{np.mean([A[(d, n)]['R_CE'].mean() for d in DS]) * 100:.1f}" for n in names]))
    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l" + "c" * 14 + "@{}}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{d}}}" for d in DS) + r" & \multicolumn{3}{c}{Average change (\%)} & Average \\",
         " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(5)) + r" \cmidrule(lr){12-14} \cmidrule(lr){15-15}",
         "Variant & " + " & ".join(["CRPS", "R-CRPS"] * 5 + ["CRPS", "ES", "R-CRPS", "R-CE"]) + r" \\", r"\midrule"]
    for i, n in enumerate(names):
        L.append(ALAB.get(n, n) + " & " + " & ".join(c[i] for c in cols) + r" \\")
        if i == 0:
            L.append(r"\midrule")
    save_tex("tab_ablation", L + [r"\bottomrule", r"\end{tabular*}"])
    dump("tab_ablation", A, list(ABLATION), ["MAE", "RMSE", "CRPS", "ES", "R_CRPS", "R_CE", "R_PICP", "rank"])


def stages(r, K=16, H=12, stride=12, cand=7):
    """Numbers sent by one owner (up) and to it (down), stage by stage, for one run of the layer; MiB of FP32 values.

    After each fit the owners receive the upper triangle of P: they need it for the variance of their own sensors, hence
    for the choice of s_k and in operation."""
    m, d1, d, r1, rr, Tv = r["m"], r["D1"] / K, r["D"] / K, r["r1"], r["rank"], r["Tv"]
    nc = int(np.ceil(Tv / stride))
    tri = lambda q: q * (q + 1) / 2
    S = [("sketch1", d1 * m + 2, d1 * r1 + 1), ("floor", cand * (tri(r1) + nc * r1 + 1), cand * nc * r1 + 1),
         ("scales", Tv * r1 + nc * H * (r1 + 3), Tv * r1 + tri(r1)), ("sketch2", d * m + 2, d * rr + 1), ("gains", tri(rr), tri(rr) + 3)]
    return {k: (u * MB, v * MB) for k, u, v in S}


def communication():
    """Fitting of the layer on the selected backbones, by stage, and the total for the FedAvg backbone."""
    R = [r for r in rows("same") if r["method"] == OURS and r["variant"] == "selected"]
    F = [(r["dataset"], stages(r)) for r in rows("same") if r["method"] == OURS and r["variant"] == "fixed"]
    raw = {(r["dataset"], r["seed"]): r["raw_MiB"] for r in rows("same") if r["method"] == "MinT (raw)" and r["variant"] == "selected"}
    S = {(r["dataset"], r["seed"]): stages(r) for r in R}
    lab = [("sketch1", "First sketch (training period)"), ("floor", "Noise floor, 7 candidates"), ("scales", "Scales $s_k$, $(c,\\beta,\\nu)$"),
           ("sketch2", "Final sketch (training + validation)"), ("gains", "Matrices $\\Lambda_k$ (up), $P$ (down)")]
    avg = lambda k, i, d: np.mean([S[(d, s)][k][i] for s in range(5)])
    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lcccccccc@{}}", r"\toprule",
         r" & \multicolumn{5}{c}{Upload per owner (MiB)} & \multicolumn{2}{c}{Average (MiB)} \\", r"\cmidrule(lr){2-6} \cmidrule(lr){7-8}",
         "Stage of the fit & " + " & ".join(DS) + r" & Upload & Download \\", r"\midrule"]
    L[0] = L[0].replace("cccccccc", "ccccccc")
    f = lambda v: "$<$0.01" if v < 0.005 else f"{v:.2f}"
    csv_ = []
    for k, n in lab:
        u = [avg(k, 0, d) for d in DS]
        dn = np.mean([avg(k, 1, d) for d in DS])
        L.append(n + " & " + " & ".join(map(f, u)) + f" & {f(np.mean(u))} & {f(dn)} \\\\")
        csv_.append([k] + u + [np.mean(u), dn])
    tot = [[sum(avg(k, i, d) for k, _ in lab) for d in DS] for i in (0, 1)]
    L += [r"\midrule", "Complete fit, selected backbones & " + " & ".join(map(f, tot[0])) + f" & {np.mean(tot[0]):.2f} & {np.mean(tot[1]):.2f} \\\\"]
    fix = [[np.mean([sum(x[i] for x in s.values()) for q, s in F if q == d]) for d in DS] for i in (0, 1)]
    L += ["Complete fit, FedAvg backbone & " + " & ".join(map(f, fix[0])) + f" & {np.mean(fix[0]):.2f} & {np.mean(fix[1]):.2f} \\\\"]
    rw = [np.mean([raw[(d, s)] for s in range(5)]) for d in DS]
    L += ["Raw residuals of all sensors & " + " & ".join(map(f, rw)) + f" & {np.mean(rw):.2f} & -- \\\\", r"\bottomrule", r"\end{tabular*}"]
    save_tex("tab_comm", L)
    save_csv("tab_comm", ["stage"] + DS + ["average_up", "average_down"], csv_ + [["total"] + tot[0] + [np.mean(tot[0]), np.mean(tot[1])], ["total_fixed"] + fix[0] + [np.mean(fix[0]), np.mean(fix[1])], ["raw"] + rw + [np.mean(rw), ""]])
    return dict(selected=(np.mean(tot[0]), np.mean(tot[1])), fixed=(np.mean(fix[0]), np.mean(fix[1])), raw=np.mean(rw))


def cost():
    """Training upload and time of the backbones."""
    t = {(k[0], k[1]): v for k, v in table("main").items()}
    avg = lambda n, m: np.mean([t[(d, n)][m].mean() for d in DS])
    f = lambda v: f"{v:,.0f}".replace(",", r"\,") if v >= 100 else f"{v:.1f}"
    B = [b for b in BASE if b != "FHF"]
    # wall-clock times while the workers of pipeline.py share the card
    raw = [[n, avg(n, "train_MiB"), avg(n, "train_s")] for n in B]
    L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrr@{}}", r"\toprule", r"Backbone & Upload (MiB) & Time (s) \\", r"\midrule"]
    L += [f"{n} & {f(u)} & {s:.0f} \\\\" for n, u, s in raw]
    L += [r"\midrule", f"All nine & {f(sum(x[1] for x in raw))} & {sum(x[2] for x in raw):.0f} \\\\", r"\bottomrule", r"\end{tabular*}"]
    save_tex("tab_cost", L)
    save_csv("tab_cost", ["method", "training_MiB", "seconds"], raw)


def spectrum():
    """Quantities behind the cutoff and the surrogate null obtained by rotating the owners in time."""
    t = pickle.load(open(os.path.join(MOD, "theory.pkl"), "rb"))["shifted"]
    L = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrccccccc@{}}", r"\toprule",
         r" & & & & & & \multicolumn{3}{c}{Synchronized sketch} & \multicolumn{2}{c}{Owners rotated in time} \\", r"\cmidrule(lr){7-9} \cmidrule(l){10-11}",
         r"Network & $D$ & $T$ & $T_e$ & $\gamma$ & Cutoff & Above cutoff & Used & Runs at $r_{\max}$ & Any above (\%) & Mean number above \\", r"\midrule"]
    csv_ = []
    for d in DS:
        x = [t[(d, s)] for s in range(5)]
        a = lambda k: np.mean([q[k] for q in x])
        lo, hi = min(q["above"] for q in x), max(q["above"] for q in x)
        ru = sorted({q["rank"] for q in x})
        L.append(f"{d} & {a('D'):.0f} & {x[0]['T']:,} & {a('Te'):,.0f}".replace(",", r"\,") + f" & {a('g'):.2f} & {a('thr'):.2f} & {lo}--{hi} & "
                 + (f"{ru[0]}--{ru[-1]}" if len(ru) > 1 else f"{ru[0]}") + f" & {sum(q['rank'] == 48 for q in x)}/5 & {100 * a('null_freq'):.0f} & {a('null_rank'):.1f} \\\\")
        csv_.append([d] + [a(k) for k in ("D", "T", "Te", "g", "thr", "above", "rank", "null_freq", "null_rank", "above_n95")])
    save_tex("tab_spectrum", L + [r"\bottomrule", r"\end{tabular*}"])
    save_csv("tab_spectrum", ["dataset", "D", "T", "Te", "gamma", "cutoff", "above", "used", "null_freq", "null_rank", "above_null95"], csv_)


def sensitivity():
    """Parameters that are not shown in the robustness figure: change against the default, averaged over networks."""
    s = {(k[0], k[2]): v for k, v in table("sweep").items()}
    ref = "m=4096"
    L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llrrrr@{}}", r"\toprule", r" & & \multicolumn{3}{c}{Change (\%)} & \\", r"\cmidrule(lr){3-5}",
         r"Parameter & Value & CRPS & ES & R-CRPS & R-CE \\", r"\midrule"]
    csv_ = []
    for k, n in (("ridge", "Ridge"), ("rho", r"Fixed $\varrho$"), ("edge", "Cutoff factor")):
        for i, q in enumerate(SWEEP[k]):
            t = f"{k}={q}"
            ch = [np.mean([(s[(d, t)][m] / s[(d, ref)][m] - 1).mean() * 100 for d in DS]) for m in ("CRPS", "ES", "R_CRPS")]
            ce = 100 * np.mean([s[(d, t)]["R_CE"].mean() for d in DS])
            star = "$^{*}$" if q == DEFAULT[k] else ""
            sg = lambda v: "0.00" if abs(v) < 0.005 else (f"{v:+.2f}").replace("-", "$-$").replace("+", "$+$")
            L.append(f"{n if i == 0 else ''} & {q:g}{star} & " + " & ".join(map(sg, ch)) + f" & {ce:.1f} \\\\")
            csv_.append([k, q] + ch + [ce])
        L.append(r"\midrule" if k != "edge" else r"\bottomrule")
    save_tex("tab_sens", L + [r"\end{tabular*}"])
    save_csv("tab_sens", ["parameter", "value", "CRPS_%", "ES_%", "R_CRPS_%", "R_CE"], csv_)


def events():
    t = {(k[0], k[1]): v for k, v in table("events").items()}
    D = ["METR-LA", "PEMS-BAY", "KnowAir"]
    B = [b for b in BASE if (D[0], b) in t]
    names = B + ["owner-independent", "local", "local + regional scale", "MinT (raw)", OURS]
    lab = {**{b: b for b in B}, **RLAB, "owner-independent": "Selected backbone", "local": "\\quad + local correction", "local + regional scale": "\\quad + local + regional scale",
           "MinT (raw)": "\\quad + MinT, raw residuals", OURS: r"\quad + \textbf{FedCHIME}"}
    f = lambda v: f"{100 * v:.2f}"
    ref = [("BS_rate", "Training frequency"), ("BS_tod", "Training frequency by time of day")]
    c = {d: mark([f(t[(d, n)]["BS"].mean()) for n in names] + [f(t[(d, "FedAvg")][k].mean()) for k, _ in ref]) for d in D}
    sd = {d: [f(t[(d, n)]["BS"].std(ddof=1)) for n in names] for d in D}
    L = [r"\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lccc@{}}", r"\toprule", "Forecast & " + " & ".join(D) + r" \\", r"\midrule"]
    for i, n in enumerate(names):
        if n == "owner-independent":
            L.append(r"\midrule")
        L.append(lab[n] + " & " + " & ".join(f"{c[d][i]} $\\pm$ {sd[d][i]}" for d in D) + r" \\")
    L.append(r"\midrule")
    for j, (_, n) in enumerate(ref):
        L.append(n + " & " + " & ".join(c[d][len(names) + j] for d in D) + r" \\")
    L.append("Event rate, test period (\\%) & " + " & ".join(f"{100 * t[(d, 'FedAvg')]['base'].mean():.1f}" for d in D) + r" \\")
    save_tex("tab_events", L + [r"\bottomrule", r"\end{tabular*}"])
    save_csv("tab_events", ["dataset", "method", "BS", "BS_std", "BS3", "BS12", "BS_rate", "BS_tod", "base", "base_train"],
             [[d, n] + [t[(d, n)]["BS"].mean(), t[(d, n)]["BS"].std(ddof=1)] + [t[(d, n)][k].mean() for k in ("BS3", "BS12", "BS_rate", "BS_tod", "base", "base_train")] for d in D for n in names])


def provenance():
    """Which code version and checkpoints stand behind every table."""
    out = {}
    for s in ("main", "same", "ablation", "events", "sweep", "scale"):
        r = rows(s)
        out[s] = dict(rows=len(r), fp=sorted({x["fp"] for x in r}), checkpoints=sorted({x["ckpt"] for x in r}))
        print(s, out[s]["rows"], out[s]["fp"], len(out[s]["checkpoints"]), "checkpoints")
    assert len({f for v in out.values() for f in v["fp"]}) == 1, "suites come from different code versions"
    json.dump(dict(out, selected=selection()), open(os.path.join(RES, "manifest.json"), "w"), indent=1)


if __name__ == "__main__":
    provenance()
    comparison(), same(), ablation(), cost(), spectrum(), sensitivity(), events()
    print("upload, download, raw (MiB)", communication())

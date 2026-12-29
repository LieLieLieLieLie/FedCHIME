"""Final aggregation of the stored test scores: targets without readings are not scored. python rescore.py

The averages that run_all.py stores run over all scored origins. Two of them contain empty targets (all sensors missing,
METR-LA only), which enter as zeros, as if they had been forecast perfectly:

* joint events: without any reading both the forecast probability and the outcome are 0. A cell (origin, horizon) is
  scored only if more than half of the sensors report, the rule that the regional scores use (this also drops one cell
  of PEMS-BAY with few readings). The training frequencies that serve as references follow the same rule.
* energy score: an origin (or, for ES_h, a cell) without any valid target contributes an exact zero to the mean. The mean
  is taken over the origins (cells) with at least one valid target. The zeros do not change the sum, so the final value is
  the stored one times the ratio of the counts; ratios between laws and their bootstrap intervals are unchanged.

The files in outputs/models are left as they were written. plots.rows() applies `apply` to every line it reads, so that all
tables, figures and quoted numbers use the final values. The main program checks them against the stored per-origin series
and writes outputs/rescore.json."""
import glob
import json
import os
from functools import lru_cache

import numpy as np

from data import META, load
from paths import MOD, RES, SERIES
from suites import EVENT

H = 12


@lru_cache(None)
def panel(ds):
    z = load(ds)
    T = len(z["mask"])
    return z["y"], z["mask"], int(T * META[ds]["split"][0]), (np.arange(T) + int(z["start"][0])) % META[ds]["spd"]


def series(name):
    return np.load(os.path.join(SERIES, name + ".npz"))


@lru_cache(None)
def es_valid(ds):
    """Scored origins of the energy score: (origins, valid origins, valid cells [n, H])."""
    org = series(f"main_{ds}_FedAvg__0")["es_org"]
    cell = panel(ds)[1][org[:, None] + np.arange(1, H + 1)].any(-1)
    return org, cell.any(-1), cell


@lru_cache(None)
def reference(ds, masked=True):
    """Event frequency of the training period, overall and by time of day."""
    y, m, t1, tod = panel(ds)
    thr, side, share = EVENT[ds]
    y, m, tod = y[:t1], m[:t1], tod[:t1]
    e = (((y - thr) * side > 0) & m).sum(1) / np.maximum(m.sum(1), 1) >= share
    ok = m.mean(1) > 0.5 if masked else np.ones(t1, bool)
    return float(e[ok].mean()), np.array([e[ok & (tod == k)].mean() for k in range(META[ds]["spd"])]), int((~ok).sum())


def brier(ds, name, masked=True):
    z = series(name)
    p, o, at = z["p"].astype(float), z["o"].astype(float), z["org"][:, None] + np.array([3, 12])
    w = panel(ds)[1][at].mean(-1) > 0.5 if masked else np.ones(at.shape, bool)
    rate, tod, _ = reference(ds, masked)
    b = lambda q, c=slice(None): float(((q - o) ** 2)[:, c][w[:, c]].mean())
    return dict(BS=b(p), BS3=b(p, [0]), BS12=b(p, [1]), BS_rate=b(rate), BS_tod=b(tod[panel(ds)[3][at]]), base=float(o[w].mean()),
                base_train=rate, cells=int(w.sum()))


def apply(rows):
    for r in rows:
        if r.get("eval") != "test":
            continue
        if "BS" in r:
            r.update(brier(r["dataset"], r["series"]))
        if "ES" in r:
            _, ok, cell = es_valid(r["dataset"])
            r["ES"] *= ok.size / ok.sum()
            r["ES_h"] *= cell.size / cell.sum()
    return rows


def main():
    raw = lambda s: [json.loads(l) for f in sorted(glob.glob(os.path.join(MOD, f"{s}_test_[0-9].jsonl"))) for l in open(f, encoding="utf8")]
    out, err = {}, {"events_unmasked": 0.0, "es": 0.0}
    for r in raw("events"):                              # without the mask, the stored scores and references are reproduced
        q = brier(r["dataset"], r["series"], masked=False)
        err["events_unmasked"] = max([err["events_unmasked"]] + [abs(q[k] - r[k]) for k in ("BS", "BS3", "BS12", "BS_rate", "BS_tod", "base", "base_train")])
    n = 0
    for r in raw("main") + raw("same"):                  # zeros of the energy score occur exactly at the empty origins
        if "ES" in r:                                    # laws of owner totals only have no energy score of the sensors
            z = series(r["series"])
            org, ok, _ = es_valid(r["dataset"])
            assert np.array_equal(z["es_org"], org)
            assert np.array_equal(z["es"] != 0, ok), r["series"]
            err["es"] = max(err["es"], abs(float(z["es"][ok].astype(float).mean()) / (r["ES"] * ok.size / ok.sum()) - 1))
            n += 1
    for ds in META:
        _, ok, cell = es_valid(ds)
        out[ds] = dict(es_origins=int(ok.size), es_origins_empty=int((~ok).sum()), es_cells=int(cell.size), es_cells_empty=int((~cell).sum()),
                       es_factor=ok.size / ok.sum(), es_h_factor=cell.size / cell.sum())
        if ds in EVENT:
            q = brier(ds, f"events_{ds}_FedAvg__0")
            z = series(f"events_{ds}_FedAvg__0")
            m = panel(ds)[1][z["org"][:, None] + np.array([3, 12])]
            t = panel(ds)[1][:panel(ds)[2]]
            out[ds].update(event_cells=int(m.shape[0] * 2), event_cells_scored=q["cells"], event_cells_empty=int((~m.any(-1)).sum()),
                           event_rate=q["base"], train_steps_dropped=reference(ds)[2], train_steps_empty=int((~t.any(-1)).sum()), train_rate=q["base_train"])
    out["check"] = dict(err, series_checked=n)
    json.dump(out, open(os.path.join(RES, "rescore.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
    assert err["events_unmasked"] < 1e-6 and err["es"] < 1e-5


if __name__ == "__main__":
    main()

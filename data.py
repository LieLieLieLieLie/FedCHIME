"""Datasets, client partitions and GPU-side windowing for FedCHIME.

Every dataset is a matrix (time x sensors) with a validity mask and, where the
provider publishes them, sensor coordinates. Splits are chronological.
"""
import gzip
import os

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "raw")
CACHE = os.path.join(HERE, "data", "cache")

# steps per day, sampling label, physical unit, split (train, val)
META = {
    "METR-LA": dict(spd=288, unit="mph", split=(0.7, 0.1), step_min=5),
    "PEMS-BAY": dict(spd=288, unit="mph", split=(0.7, 0.1), step_min=5),
    "KnowAir": dict(spd=8, unit="ug/m3", split=(0.6, 0.2), step_min=180),
    "Solar": dict(spd=144, unit="MW", split=(0.7, 0.1), step_min=10),
    "Electricity": dict(spd=24, unit="kWh", split=(0.7, 0.1), step_min=60),
}
DATASETS = list(META)


def _load_raw(name):
    coords = None
    if name in ("METR-LA", "PEMS-BAY"):
        df = pd.read_csv(os.path.join(RAW, name + ".csv"), index_col=0)
        y = df.values.astype(np.float32)
        idx = pd.to_datetime(df.index)
        start = (int(idx[0].hour * 12 + idx[0].minute // 5), int(idx[0].dayofweek))
        mask = y > 0
        ids = [str(c) for c in df.columns]
        if name == "METR-LA":
            m = pd.read_csv(os.path.join(RAW, "graph_sensor_locations.csv"))
            m["sensor_id"] = m["sensor_id"].astype(str)
            m = m.set_index("sensor_id").loc[ids]
            coords = m[["longitude", "latitude"]].values
        else:
            m = pd.read_csv(os.path.join(RAW, "PEMS-BAY-META.csv"))
            m["sensor_id"] = m["sensor_id"].astype(str)
            m = m.set_index("sensor_id").loc[ids]
            coords = m[["Longitude", "Latitude"]].values
    elif name == "KnowAir":
        a = np.load(os.path.join(RAW, "KnowAir.npy"), mmap_mode="r", allow_pickle=False)
        y = np.array(a[..., -1], dtype=np.float32)
        mask = np.isfinite(y)
        c = pd.read_csv(os.path.join(RAW, "city.txt"), sep=r"\s+", header=None)
        coords = c.iloc[:, [2, 3]].values
        start = (0, 3)  # 2015-01-01 00:00 UTC, a Thursday
    else:
        f = {"Solar": "solar_AL.txt.gz", "Electricity": "electricity.txt.gz"}[name]
        with gzip.open(os.path.join(RAW, f), "rt") as fh:
            y = np.loadtxt(fh, delimiter=",", dtype=np.float32)
        mask = np.ones_like(y, dtype=bool)
        start = (0, 6 if name == "Solar" else 6)  # 2006-01-01 and 2012-01-01, Sundays
    return y, mask, coords, start


def _ffill(y, mask):
    y = np.where(mask, y, np.nan)
    df = pd.DataFrame(y).ffill().bfill()
    return df.fillna(0.0).values.astype(np.float32)


def load(name):
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, name + ".npz")
    if not os.path.exists(f):
        y, mask, coords, start = _load_raw(name)
        np.savez(f, y=_ffill(y, mask), mask=mask,
                 coords=np.zeros((0, 2)) if coords is None else coords.astype(np.float64),
                 start=np.array(start))
    z = np.load(f)
    return dict(y=z["y"], mask=z["mask"], start=tuple(int(v) for v in z["start"]),
                coords=None if len(z["coords"]) == 0 else z["coords"], **META[name], name=name)


def partition(d, K, mode, seed=0):
    """Assign sensors to K clients. mode: 'geo' (balanced spatial cells) or 'random'."""
    N = d["y"].shape[1]
    rng = np.random.default_rng(1000 + seed)
    if mode == "geo" and d["coords"] is not None:
        # balanced recursive bisection along the longer axis: contiguous service areas
        groups = [np.arange(N)]
        c = d["coords"].copy()
        c[:, 0] *= np.cos(np.deg2rad(c[:, 1].mean()))
        while len(groups) < K:
            j = int(np.argmax([len(g) for g in groups]))
            g = groups.pop(j)
            ax = int(np.argmax(c[g].max(0) - c[g].min(0)))
            o = g[np.argsort(c[g, ax], kind="stable")]
            groups += [o[: len(o) // 2], o[len(o) // 2:]]
    else:
        p = rng.permutation(N)
        groups = np.array_split(p, K)
    return [np.sort(g) for g in groups]


class Panel:
    """GPU copy of one dataset with client layout [K, Nmax]."""

    def __init__(self, name, K=16, mode="geo", seed=0, L=12, H=12, device="cuda"):
        d = load(name)
        self.d, self.name, self.K, self.L, self.H = d, name, K, L, H
        self.device = device
        self.groups = partition(d, K, mode, seed)
        T, N = d["y"].shape
        self.T, self.N = T, N
        self.nmax = max(len(g) for g in self.groups)
        idx = np.zeros((K, self.nmax), dtype=np.int64)
        on = np.zeros((K, self.nmax), dtype=bool)
        for k, g in enumerate(self.groups):
            idx[k, : len(g)] = g
            on[k, : len(g)] = True
        self.idx = torch.as_tensor(idx, device=device)
        self.on = torch.as_tensor(on, device=device)
        self.n_k = self.on.sum(1).float()
        a, b = d["split"]
        self.t1, self.t2 = int(T * a), int(T * (a + b))
        y = torch.as_tensor(d["y"], device=device)
        m = torch.as_tensor(d["mask"], device=device)
        tr, mt = y[: self.t1], m[: self.t1].float()
        # statistics are computed per sensor by its owner; nothing is pooled
        cnt = mt.sum(0).clamp(min=1)
        self.mu = (tr * mt).sum(0) / cnt
        self.sd = (((tr - self.mu) ** 2 * mt).sum(0) / cnt).sqrt().clamp(min=1e-3)
        self.y, self.m = y, m
        self.z = (y - self.mu) / self.sd
        t = torch.arange(T, device=device)
        s0, d0 = d["start"]
        self.tod = ((t + s0) % d["spd"])
        self.dow = (((t + s0) // d["spd"]) + d0) % 7
        self.spd = d["spd"]

    def origins(self, split):
        """Forecast origins t: inputs t-L+1..t, targets t+1..t+H, all inside the split."""
        lo, hi = {"train": (0, self.t1), "val": (self.t1, self.t2), "test": (self.t2, self.T)}[split]
        return torch.arange(max(lo, self.L) + self.L - 1 if split == "train" else lo + self.L - 1,
                            hi - self.H, device=self.device)

    def batch(self, t):
        """x [B,L,N], targets [B,H,N], mask, tod, dow at the origin."""
        o = torch.arange(-self.L + 1, 1, device=self.device)
        h = torch.arange(1, self.H + 1, device=self.device)
        ti, th = t[:, None] + o, t[:, None] + h
        return self.z[ti], self.z[th], self.m[th], self.tod[t], self.dow[t]

"""Federated training of the forecasting backbone and of all neural baselines.

All K clients are trained in parallel on the GPU: parameters carry a leading
client axis, so local training is exact and independent, and a communication
round only edits that axis. Every method uses the same encoder, probabilistic
head, loss, optimizer, number of rounds and model selection on validation data.

The baselines are re-implementations of the core federated mechanism of the
cited papers on this common backbone, not the authors' released code.

Causality: no forecast may depend on other origins of the same batch. The prompt
normalization of AutoFed therefore uses stored statistics of the training period
in validation and deployment, because statistics of the evaluation batch would
let later origins influence earlier forecasts.
"""
import copy
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

DEV = "cuda"
AUTOFED_NORM = "running"
METHODS = ["FedAvg", "FedGTP", "FUELS", "MPFedAvg", "FedSTGD", "AutoFed", "FedDis", "SC-FSGL", "Atlas"]


class SLinear(nn.Module):
    """K independent linear layers with common initialization."""

    def __init__(self, K, i, o, zero=False):
        super().__init__()
        w = torch.zeros(i, o)
        if not zero:
            nn.init.xavier_uniform_(w)
        self.w = nn.Parameter(w.expand(K, i, o).clone())
        self.b = nn.Parameter(torch.zeros(K, 1, o))

    def forward(self, x):
        s = x.shape
        return torch.baddbmm(self.b, x.reshape(s[0], -1, s[-1]), self.w).reshape(*s[:-1], -1)


class SMLP(nn.Module):
    def __init__(self, K, i, h, o):
        super().__init__()
        self.a, self.b = SLinear(K, i, h), SLinear(K, h, o)

    def forward(self, x):
        return self.b(F.gelu(self.a(x)))


class Encoder(nn.Module):
    """Temporal embedding, two rounds of intra-client graph mixing and channel MLPs."""

    def __init__(self, P, d=96, e=16, extra=0, inter=None):
        super().__init__()
        K, n = P.K, P.nmax
        self.P, self.inter = P, inter
        self.node = nn.Parameter(torch.randn(K, n, e) * 0.1)
        self.tod = nn.Parameter(torch.zeros(K, P.spd, e))
        self.dow = nn.Parameter(torch.zeros(K, 7, e))
        self.inp = SLinear(K, P.L + 3 * e + extra, d)
        self.gw = nn.ModuleList([SLinear(K, d, d) for _ in range(2)])
        self.ff = nn.ModuleList([SMLP(K, d, 2 * d, d) for _ in range(2)])
        self.e2 = SLinear(K, e, e)
        self.loc = nn.ModuleList([SMLP(K, d + e, d, 16) for _ in range(2)])      # intra-client dynamic mixing
        self.gl = nn.ModuleList([SLinear(K, d, d) for _ in range(2)])
        if inter == "gtp":           # FedGTP: polynomial activation decomposition, order 2
            self.ge = nn.Parameter(torch.randn(K, n, 10) * 0.1)
            self.poly = nn.Parameter(torch.tensor([0.0, 1.0, 0.5]).expand(K, 3).clone())
            self.gi = nn.ModuleList([SLinear(K, d, d) for _ in range(2)])
        if inter == "stgd":          # FedSTGD: dynamic inner-product adjacency
            self.phi = nn.ModuleList([SMLP(K, d + e, d, 16) for _ in range(2)])
            self.gi = nn.ModuleList([SLinear(K, d, d) for _ in range(2)])

    def tokens(self, x, tod, dow):
        P = self.P
        h = x[:, :, P.idx].permute(2, 0, 3, 1)                       # K,B,n,L
        last = h[..., -1:]
        B = h.shape[1]
        nd = self.node[:, None].expand(-1, B, -1, -1)
        t = self.tod[:, tod][:, :, None].expand(-1, -1, P.nmax, -1)
        w = self.dow[:, dow][:, :, None].expand(-1, -1, P.nmax, -1)
        return torch.cat([h[..., :-1] - last, last, nd, t, w], -1), last

    def mix(self, l, A, h, on):
        nd = self.node[:, None].expand(-1, h.shape[1], -1, -1)
        f = torch.tanh(self.loc[l](torch.cat([h, nd], -1))) * on
        agg = torch.einsum("kbne,kbnd->kbed", f, h) / self.P.n_k[:, None, None, None]
        return self.gw[l](torch.einsum("kij,kbjd->kbid", A, h)) + self.gl[l](torch.einsum("kbne,kbed->kbnd", f, agg))

    def collab(self, l, h, on):
        """Collaborative message of graph layer l: a secure sum of low-rank projected states."""
        P = self.P
        if self.inter == "gtp":
            E1 = self.ge * P.on[..., None]
            E2 = (E1[..., :, None] * E1[..., None, :]).flatten(2)
            E0 = P.on[..., None].float()
            q = 0
            for c, f in enumerate((E0, E1, E2)):
                agg = torch.einsum("kne,kbnd->bed", f, h * on) / P.N
                q = q + self.poly[:, c, None, None, None] * torch.einsum("kne,bed->kbnd", f, agg)
            return self.gi[l](q)
        if self.inter == "stgd":
            nd = self.node[:, None].expand(-1, h.shape[1], -1, -1)
            f = torch.tanh(self.phi[l](torch.cat([h, nd], -1))) * on
            agg = torch.einsum("kbne,kbnd->bed", f, h) / P.N
            return self.gi[l](torch.einsum("kbne,bed->kbnd", f, agg))
        return 0.0

    def forward(self, x, tod, dow, extra=None):
        P = self.P
        z, last = self.tokens(x, tod, dow)
        if extra is not None:
            z = torch.cat([z, extra], -1)
        h = self.inp(z)
        on = P.on[:, None, :, None].float()
        A = F.relu(self.node @ self.e2(self.node).transpose(1, 2))
        A = A.masked_fill(~P.on[:, None, :], -1e9).softmax(-1)
        for l in range(2):
            m = self.mix(l, A, h, on)
            m = m + self.collab(l, h, on)
            h = h + F.gelu(m)
            h = h + self.ff[l](h)
        return h, last


class Head(nn.Module):
    def __init__(self, P, d):
        super().__init__()
        self.H, self.o = P.H, SLinear(P.K, d, 2 * P.H)

    def forward(self, h):
        o = self.o(h)
        return o[..., :self.H], o[..., self.H:]


def cos(a, b):
    return F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).transpose(-1, -2)


class Model(nn.Module):
    def __init__(self, P, method, d=96, norm=None):
        super().__init__()
        self.P, self.method, self.d, self.norm = P, method, d, norm or AUTOFED_NORM
        K = P.K
        self.enc = Encoder(P, d, extra=16 if method == "AutoFed" else 0,
                           inter={"FedGTP": "gtp", "FedSTGD": "stgd"}.get(method))
        self.head = Head(P, 2 * d if method == "Atlas" else d)
        if method == "AutoFed":
            self.ae_e, self.ae_d = SMLP(K, P.L, 32, 16), SMLP(K, 16, 32, P.L)
            self.pe, self.ad = SMLP(K, 16, 32, 16), SLinear(K, 16, 16)
            self.bn_g, self.bn_b = nn.Parameter(torch.ones(K, 1, 1, 16)), nn.Parameter(torch.zeros(K, 1, 1, 16))
            self.register_buffer("run_m", torch.zeros(K, 1, 1, 16)), self.register_buffer("run_v", torch.ones(K, 1, 1, 16))
        if method == "FUELS":
            self.hw = nn.Parameter(torch.ones(K, 1))
        if method == "FedDis":
            self.enc_g, self.head_g = Encoder(P, d), Head(P, d)
            self.W = nn.Parameter((torch.randn(16, d) * 0.1).expand(K, 16, d).clone())
            self.qs, self.sc = SLinear(K, d, d), SMLP(K, d, d, 16)
            self.register_buffer("Lb", torch.randn(K, 16, d) * 0.1)
            self.club = SMLP(K, d, d, 2 * d)
            self.att = SMLP(K, d, 32, 1)
        if method in ("SC-FSGL", "Atlas"):
            I = 32 if method == "SC-FSGL" else 10
            self.code = nn.Parameter((torch.randn(I, d) * 0.1).expand(K, I, d).clone())
        if method == "SC-FSGL":
            self.mk, self.qy = SLinear(K, d, d), SLinear(K, d, d)

    def moments(self, g):
        """Mean and variance of the AutoFed prompts. 'origin': over the owner's sensors at one origin;
        'running': over a training batch, replaced by stored training-period statistics at inference."""
        on = self.P.on[:, None, :, None].float()
        dims = (2,) if self.norm == "origin" else (1, 2)
        c = on.sum(2, keepdim=True) * (1 if self.norm == "origin" else g.shape[1])
        mu = (g * on).sum(dims, keepdim=True) / c
        return mu, ((g - mu) ** 2 * on).sum(dims, keepdim=True) / c

    @torch.no_grad()
    def refresh(self, x, tod, dow):
        """Stored prompt statistics from training origins, after every aggregation (each owner on its own data)."""
        z0, _ = self.enc.tokens(x, tod, dow)
        self.run_m[:], self.run_v[:] = self.moments(self.ad(self.pe(self.ae_e(z0[..., :self.P.L]))))

    def forward(self, x, tod, dow, train=False):
        P, m, aux = self.P, self.method, 0.0
        if m == "AutoFed":
            z0, _ = self.enc.tokens(x, tod, dow)
            z0 = z0[..., :P.L]
            p = self.ae_e(z0)
            rec = (self.ae_d(p) - z0).abs().mean(-1)
            g = self.ad(self.pe(p))
            mu, v = self.moments(g) if train or self.norm == "origin" else (self.run_m, self.run_v)
            h, last = self.enc(x, tod, dow, (g - mu) / (v + 1e-5).sqrt() * self.bn_g + self.bn_b)
            aux = ("ratio", rec)
        else:
            h, last = self.enc(x, tod, dow)
        if m == "Atlas":
            a = (torch.einsum("kbnd,kid->kbni", F.normalize(h, dim=-1), F.normalize(self.code, dim=-1)) / 0.1).softmax(-1)
            h = torch.cat([h, torch.einsum("kbni,kid->kbnd", a, self.code)], -1)
        if m == "SC-FSGL":
            M = torch.sigmoid(self.mk(h))
            ln = lambda v: F.layer_norm(v, v.shape[-1:])
            Fc, Fo = torch.tanh((1 + ln(M)) * h), torch.tanh((1 + ln(1 - M)) * h)
            s = torch.einsum("kbnd,kid->kbni", self.qy(Fc), self.code) / math.sqrt(self.d)
            top = s.topk(2, -1).indices
            if train:
                sim = torch.einsum("kbnd,kid->kbni", F.normalize(Fc, dim=-1), F.normalize(self.code, dim=-1)) / 0.1
                aux = 0.1 * (F.cross_entropy(sim.flatten(0, 2), top[..., 0].flatten(), reduction="none").reshape(sim.shape[:3]))
            h = h + torch.einsum("kbni,kid->kbnd", s.softmax(-1), self.code) + Fc + Fo
        dm, ds = self.head(h)
        if m == "FedDis":
            w = self.sc(h).softmax(-1)
            Dh = torch.einsum("kbni,kid->kbnd", w, self.Lb.clone())
            dm, ds = self.head(h + Dh)
            S, _ = self.enc_g(x, tod, dow)
            Sh = torch.einsum("kbni,kid->kbnd", (torch.einsum("kbnd,kid->kbni", self.qs(S), self.W) / math.sqrt(self.d)).softmax(-1), self.W)
            gm, gs = self.head_g(S + Sh)
            dm, ds = dm + gm, ds + gs
            if train:
                with torch.no_grad():
                    new = torch.einsum("kbni,kbnd->kid", w, h) / w.sum((1, 2))[..., None].clamp(min=1e-3)
                    self.Lb.mul_(0.5).add_(0.5 * new)
                q = self.club(Dh)
                qm, ql = q[..., :self.d], torch.tanh(q[..., self.d:])
                lq = lambda s_: -0.5 * ((s_ - qm) ** 2 / ql.exp() + ql).mean(-1)
                perm = torch.randperm(S.shape[1], device=S.device)
                aux = 0.01 * (lq(S) - lq(S[:, perm])) - 0.1 * lq(S.detach())
        if m == "FUELS" and train:
            aux = ("proto", h)
        return last + dm, F.softplus(ds + 0.5) + 1e-2, aux


SHARED = {  # parameter-name prefixes that take part in aggregation
    "FedAvg": lambda n: "node" not in n,
    "MPFedAvg": lambda n: "node" not in n,
    "FedGTP": lambda n: "node" not in n and ".ge" not in n,
    "FedSTGD": lambda n: "node" not in n,
    "FUELS": lambda n: False,
    "AutoFed": lambda n: n.startswith(("ae_", "ad.")),
    "FedDis": lambda n: n.startswith(("enc_g", "head_g", "qs")) and "node" not in n,
    "SC-FSGL": lambda n: n == "code",
    "Atlas": lambda n: n == "code",
}


def client_graph(P):
    c = P.d["coords"]
    K = P.K
    if c is None:
        A = torch.ones(K, K)
    else:
        cc = torch.stack([torch.as_tensor(c[g].mean(0)) for g in P.groups])
        D = torch.cdist(cc, cc)
        A = torch.zeros(K, K)
        A.scatter_(1, D.topk(min(5, K), largest=False).indices, 1.0)
        A = ((A + A.T) > 0).float()
    A.fill_diagonal_(1)
    s = A.sum(1).rsqrt()
    A = s[:, None] * A * s
    return (A / A.sum(1, keepdim=True)).to(DEV)


def nll(mu, sg, Y, nu=5.0):
    return torch.log(sg) + (nu + 1) / 2 * torch.log1p(((Y - mu) / sg) ** 2 / nu)


@torch.no_grad()
def aggregate(net, method, P, w, G, stats):
    named = dict(net.named_parameters())
    shared = [n for n in named if SHARED[method](n)]
    up = sum(named[n][0].numel() for n in shared)
    if method == "MPFedAvg":
        mix = 0.8 * G + 0.2 * torch.eye(P.K, device=DEV)
    elif method == "FedDis":
        hg = stats["hg"]
        mix = (cos(hg, hg) / 0.3).softmax(-1)
        W = net.W.clone()
        sim = cos(W.flatten(0, 1), W.flatten(0, 1)).reshape(P.K, 16, P.K, 16)
        for k in range(P.K):
            s = sim[k].clone()
            s[:, k] = -1
            v, i = s.reshape(16, -1).topk(3, -1)
            ok = (v > 0.3).float()
            pool = W.reshape(-1, W.shape[-1])[i]
            avg = (pool * ok[..., None]).sum(1) / ok.sum(1, keepdim=True).clamp(min=1)
            net.W[k] = torch.where(ok.sum(1, keepdim=True) > 0, avg, W[k])
        up += net.W[0].numel() + hg.shape[1]
    else:
        mix = w.expand(P.K, -1)
    if method == "Atlas":
        ref = (net.code * w[:, None, None]).sum(0) if stats.get("Q") is None else stats["Q"]
        al = []
        for k in range(P.K):
            c = (1 - cos(ref, net.code[k])).cpu().numpy()
            al.append(net.code[k][torch.as_tensor(linear_sum_assignment(c)[1], device=DEV)])
        stats["Q"] = (torch.stack(al) * w[:, None, None]).sum(0)
        net.code[:] = stats["Q"]
    else:
        for n in shared:
            p = named[n]
            p[:] = torch.einsum("ij,j...->i...", mix, p)
    if method == "FUELS":
        R = stats["proto"] / stats["cnt"].clamp(min=1)[..., None]                    # K,bins,d
        q = R.softmax(-1)
        M = 0.5 * (q[:, None] + q[None])
        js = 0.5 * ((q[:, None] * (q[:, None] / M).log()) + (q[None] * (q[None] / M).log())).sum(-1).mean(-1)
        pos = (js <= js.flatten().median()).float()
        neg = 1 - pos
        stats["PR"] = torch.einsum("ij,jbd->ibd", pos / pos.sum(1, keepdim=True).clamp(min=1), R)
        stats["NR"] = torch.einsum("ij,jbd->ibd", neg / neg.sum(1, keepdim=True).clamp(min=1), R)
        up = R[0].numel()
        stats["proto"].zero_(), stats["cnt"].zero_()
    return up


def online_floats(method, steps, bs, d):
    """Floats uploaded per client and round by collaborative backbones: summed messages of
    two graph layers for every local mini-batch, forward and backward pass."""
    return 2 * steps * bs * {"FedGTP": 1 + 10 + 100, "FedSTGD": 16}.get(method, 0) * d * 2


def train(P, method, seed=0, rounds=100, steps=50, bs=48, lr=2e-3, d=96, norm=None):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = Model(P, method, d, norm).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, rounds, lr / 20)
    org, w = P.origins("train"), P.n_k / P.n_k.sum()
    G, bins = client_graph(P), 24
    stats = dict(proto=torch.zeros(P.K, bins, d, device=DEV), cnt=torch.zeros(P.K, bins, device=DEV))
    best, up, t0, hist = (1e9, None), 0, time.time(), []
    vo = P.origins("val")
    vo = vo[torch.linspace(0, len(vo) - 1, 768, device=DEV).long()]
    for r in range(rounds):
        net.train()
        for s in range(steps):
            t = org[torch.randint(len(org), (bs,), device=DEV)]
            x, y, m, tod, dow = P.batch(t)
            Y = y[:, :, P.idx].permute(2, 0, 3, 1)
            M = m[:, :, P.idx].permute(2, 0, 3, 1).float() * P.on[:, None, :, None]
            mu, sg, aux = net(x, tod, dow, train=True)
            per = (nll(mu, sg, Y) * M).sum((1, 2, 3)) / M.sum((1, 2, 3)).clamp(min=1)
            on = P.on[:, None, :].float()
            if isinstance(aux, tuple) and aux[0] == "ratio":
                rec = (aux[1] * on).sum((1, 2)) / (on.sum((1, 2)) * bs)
                mae = ((mu - Y).abs() * M).sum((1, 2, 3)) / M.sum((1, 2, 3)).clamp(min=1)
                per = per + (rec / mae.clamp(min=1e-3)).detach().clamp(max=1) * rec
            elif isinstance(aux, tuple):
                h = (aux[1] * on[..., None]).sum(2) / on.sum(2)[..., None]              # K,B,d
                b = tod * bins // P.spd
                with torch.no_grad():
                    oh = F.one_hot(b, bins).float()
                    stats["proto"] += torch.einsum("bi,kbd->kid", oh, h)
                    stats["cnt"] += oh.sum(0)
                h2 = net(torch.roll(x, 1, 1), tod, dow, train=True)[2][1]
                h2 = (h2 * on[..., None]).sum(2) / on.sum(2)[..., None]
                sim = cos(h, h2) / 0.1
                hard = F.relu(sim.detach() * net.hw[..., None])
                e = sim.exp()
                dg = e.diagonal(dim1=1, dim2=2)
                intra = -torch.log(dg / (dg + (hard * (e - torch.diag_embed(dg))).mean(-1) + 1e-6)).mean(-1)
                per = per + 0.05 * intra
                if "PR" in stats:
                    a = (F.normalize(h, dim=-1) * F.normalize(stats["PR"][:, b], dim=-1)).sum(-1) / 0.1
                    n_ = (F.normalize(h, dim=-1) * F.normalize(stats["NR"][:, b], dim=-1)).sum(-1) / 0.1
                    per = per + 0.05 * F.softplus(n_ - a).mean(-1)
            elif torch.is_tensor(aux):
                per = per + (aux * on).sum((1, 2)) / (on.sum((1, 2)) * bs)
            if method == "SC-FSGL":
                sc = torch.ones(P.K, 1, 1, 1, device=DEV, requires_grad=True)
                l2 = ((mu * sc - Y) ** 2 * M).sum((1, 2, 3)) / M.sum((1, 2, 3)).clamp(min=1)
                g = torch.autograd.grad(l2.sum(), sc, create_graph=True)[0].flatten()
                per = per + 0.01 * g ** 2
            opt.zero_grad(set_to_none=True)
            per.sum().backward()
            with torch.no_grad():                                                    # per-client clipping
                gs = [p.grad for p in net.parameters() if p.grad is not None]
                nrm = torch.sqrt(sum((g.flatten(1) ** 2).sum(1) for g in gs))
                sc_ = (5.0 / nrm.clamp(min=5.0))
                for g in gs:
                    g.mul_(sc_.reshape(-1, *[1] * (g.dim() - 1)))
            opt.step()
        if method == "FedDis":
            with torch.no_grad():
                h, _ = net.enc_g(x, tod, dow)
                a = net.att(h).masked_fill(~P.on[:, None, :, None], -1e9).softmax(2)
                stats["hg"] = (a * h).sum(2).mean(1)
        up += aggregate(net, method, P, w, G, stats)
        up += online_floats(method, steps, bs, d)
        if method == "AutoFed" and net.norm == "running":
            x, _, _, tod, dow = P.batch(org[torch.randint(len(org), (256,), device=DEV)])
            net.refresh(x, tod, dow)
        sch.step()
        if (r + 1) % 2 == 0:
            v = validate(P, net, vo)
            hist.append((r + 1, v))
            if v < best[0]:
                best = (v, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1])
    info = dict(train_s=time.time() - t0, up_MB=up * 4 / 2 ** 20, val=best[0], hist=hist,
                params=sum(p[0].numel() for p in net.parameters()))
    return net.eval(), info


@torch.no_grad()
def validate(P, net, org):
    net.eval()
    tot = cnt = 0.0
    for i in range(0, len(org), 256):
        x, y, m, tod, dow = P.batch(org[i:i + 256])
        mu, sg, _ = net(x, tod, dow)
        Y = y[:, :, P.idx].permute(2, 0, 3, 1)
        M = m[:, :, P.idx].permute(2, 0, 3, 1).float() * P.on[:, None, :, None]
        tot += float((nll(mu, sg, Y) * M).sum())
        cnt += float(M.sum())
    return tot / cnt


@torch.no_grad()
def predict(P, net, split, bs=256):
    """Origins, location and scale [T,N,H] in the owner's standardized units."""
    org = P.origins(split)
    mu = torch.zeros(len(org), P.N, P.H, device=DEV)
    sg = torch.zeros_like(mu)
    for i in range(0, len(org), bs):
        x, _, _, tod, dow = P.batch(org[i:i + bs])
        a, b, _ = net(x, tod, dow)
        mu[i:i + bs, P.idx[P.on]] = a.transpose(0, 1)[:, P.on]
        sg[i:i + bs, P.idx[P.on]] = b.transpose(0, 1)[:, P.on]
    return org, mu, sg

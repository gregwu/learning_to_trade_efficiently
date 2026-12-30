"""The paper's three arms on one-minute bars, one walk-forward fold (scripts/bars/README.md).

    python scripts/bars/run.py --fold test1 --seeds 0 1 2

Stages, each frozen before the next: a LeJEPA encoder of 15-minute views -> World Model (a causal transformer that
forecasts the next view's latent) / Frozen Return (the same transformer ranking the next window's return) -> a policy
head on the Sharpe ratio after costs; Supervised: the transformer and the head end to end. Simple: the same head on a
dozen hand-made momentum / volume features -- what the latents have to beat.

A day has 25 windows of 15 minutes that start 1-14 minutes after the open (one shift a day and copy). The decision for
window v reads the bars before it alone; the trade goes in at the first print at or after the window's SECOND minute
and out at its last print, hedged with SPY; windows 3..24 are traded (22 a day, as the paper).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts" / "v2")]
from causal_fwm import paths  # noqa: E402
from train_sharpe_decoder import Decoder, ranks  # noqa: E402
from train_wm_e2e import Predictor, SIGReg, rank_loss  # noqa: E402

BARS = paths.DATA / "bars"
# train from, test from, test to (exclusive). Settings are looked at on "val" alone.
FOLDS = {"val": ("2024-10-01", "2025-10-01", "2026-01-01"),
         "test1": ("2024-10-01", "2026-01-01", "2026-06-01"),
         "test2": ("2024-10-01", "2026-06-01", "2026-11-01")}
W, NW, NB, K, BACK, V0 = 15, 25, 8, 64, 2, 3          # minutes, windows, buckets, latent dims, days back, first traded
NT = NW - V0                                          # 22 traded windows
YEAR = (252 * NT) ** .5
dev = "cuda"
amp = lambda: torch.autocast("cuda", torch.bfloat16)  # noqa: E731


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Data:
    def __init__(self, fold, cap_days=None):
        z = np.load(BARS / "daily.npz")
        days, lo, te, hi = z["days"], *FOLDS[fold]
        a, b, c = np.searchsorted(days, [lo, te, hi])
        if cap_days:
            a = b - cap_days
        self.a, self.days = a, days[a:c]
        self.ntr, self.D = b - a, c - a
        x = np.load(BARS / "bars.npy", mmap_mode="r")
        el = z["elig"]
        # stocks that are eligible on some day of the span; which day is each row's own flag (this only saves memory)
        self.stocks = np.flatnonzero(el[:, a:c].any(1))
        self.S = len(self.stocks)
        self.spy = torch.from_numpy(np.array(x[0, a:c])).to(dev)
        self.B = torch.empty(self.D, self.S, 390, 6, device=dev)
        for s in range(0, self.S, 64):
            self.B[:, s:s + 64] = torch.from_numpy(np.stack([x[i, a:c] for i in self.stocks[s:s + 64]])).to(dev).transpose(0, 1)
        self.elig = torch.from_numpy(el[self.stocks, a:c].T.copy()).to(dev)
        self.half = torch.from_numpy(z["half"][self.stocks, a:c].T.copy()).to(dev)
        # a day's rows with a decision: (day, stock), sorted by day
        self.rows = self.elig.nonzero()
        self.off = torch.searchsorted(self.rows[:, 0].contiguous(), torch.arange(self.D + 1, device=dev))
        self.nr = int(self.off[self.ntr])                                 # rows of the training days
        g = np.random.default_rng(7)
        self.shift = np.stack([g.permutation(np.arange(1, W)) for _ in range(self.D)], 1)   # copy, day
        log(fold, "train", self.days[0], self.days[self.ntr - 1], "test", self.days[self.ntr], self.days[-1],
            "stock-days", self.nr, len(self.rows) - self.nr)

    def views(self, d, copy):
        """Day d's (S, NW, W, 6) windows on copy ``copy`` and which exist (a trade before the window starts)."""
        s = int(self.shift[copy, d])
        v = self.B[d, :, s:s + W * NW].reshape(self.S, NW, W, 6)
        return v, torch.isfinite(v[:, :, 0, 3])

    def trades(self, copy, lo, hi):
        """The decisions of the rows of days lo..hi: ret, cost (bp), log vol, vol, ok -- each (rows, NT)."""
        out = []
        for d in range(lo, hi):
            s, r = int(self.shift[copy, d]), self.rows[self.off[d]:self.off[d + 1], 1]
            x = self.B[d, r]
            e = s + W * torch.arange(V0, NW, device=dev)                  # the window's first minute
            def leg(x):
                has = x[..., 5] > 0
                idx = torch.where(has, torch.arange(390, device=dev), 10 ** 6)
                nxt = idx.flip(-1).cummin(-1).values.flip(-1)[..., e + 1]
                there = nxt <= e + W - 1
                p0 = x[..., 0].gather(-1, nxt.clamp(max=389))
                return torch.where(there, (x[..., e + W - 1, 3] / p0).log() * 1e4, 0.), there, nxt.clamp(max=389)
            y, there, at = leg(x)
            m = self.spy[d]
            hedge = (m[e + W - 1, 3][None] / m[:, 0][at]).log() * 1e4     # SPY over the stock's own round trip
            y = torch.where(there, y - hedge, 0.)
            lc = x[..., 3].log()
            r2 = F.pad((lc[:, 1:] - lc[:, :-1]).square(), (1, 0)).nan_to_num(0)
            cs = F.pad(r2.cumsum(1), (1, 0))
            vol = ((cs[:, e] - cs[:, e - 45 + 1]) / 44).clamp_min(0).sqrt() * 1e4   # the 45 minutes before the decision
            ok = torch.isfinite(x[:, e - W * V0, 3])
            out.append((y, 2 * self.half[d, r][:, None].expand(-1, NT), vol.clamp_min(.5), ok))
        y, c, v, ok = (torch.cat(t) for t in zip(*out))
        return y.nan_to_num(0), c, v, ok

    def simple(self, copy, lo, hi):
        """Hand-made features of the same decisions, from the bars before the window."""
        out = []
        for d in range(lo, hi):
            s, r = int(self.shift[copy, d]), self.rows[self.off[d]:self.off[d + 1], 1]
            x = self.B[d, r]
            e = s + W * torch.arange(V0, NW, device=dev) - 1              # the last bar read
            lc, op = x[..., 3].log(), x[:, :1, 0].log()
            f = [lc[:, e] - lc[:, e - n] for n in (1, 2, 5, 15, 30, 44)] + [lc[:, e] - op]
            prev = self.B[d - 1, r] if d else x * float("nan")
            f += [(op - prev[:, -1:, 3].log()).expand(-1, NT), (lc[:, e] - prev[:, e + W, 3].log()),
                  prev[:, e + W, 3].log() - prev[:, e, 3].log()]          # gap, a day's return, yesterday's same window
            cv = F.pad(x[..., 4].cumsum(1), (1, 0))
            v15, vday = cv[:, e + 1] - cv[:, e - 14], cv[:, e + 1] / (e + 1)
            f += [(v15 / 15 / vday.clamp_min(1)).clamp_min(1e-3).log()]
            hi_, lo_ = (torch.stack([g(x[:, q - 14:q + 1], 1) for q in e.tolist()], 1) for g in
                        (lambda t, k: t[..., 1].amax(k), lambda t, k: t[..., 2].amin(k)))
            f += [((x[:, e, 3] - lo_) / (hi_ - lo_).clamp_min(1e-6)) - .5]
            out.append(torch.stack(f, -1).nan_to_num(0, 0, 0))
        return torch.cat(out)


# ---------------------------------------------------------------- encoder
def norm_views(v):
    """(.., NB, 6) -> each view normalised by itself: prices together, log volume, log trades."""
    p, q = v[..., :4], torch.log1p(v[..., 4:])
    m = p.mean((-1, -2), keepdim=True)
    p = (p - m) / ((p - m).square().mean((-1, -2), keepdim=True) + 1e-8 * m.square()).sqrt().clamp_min(1e-6)
    q = (q - q.mean(-2, keepdim=True)) / (q.var(-2, keepdim=True, correction=0) + 1e-2).sqrt()
    return torch.cat([p, q], -1)


def bucket(v, b):
    """(n, W, 6) one-minute rows, (n, W) the bucket of each -> (n, NB, 6) bars."""
    n = len(v)
    def red(x, how, init):
        return torch.full((n, NB), init, device=v.device).scatter_reduce(1, b, x, how, include_self=True)
    t = torch.arange(W, device=v.device).expand(n, W)
    first = torch.full((n, NB), W, device=v.device).scatter_reduce(1, b, t, "amin")
    last = torch.zeros((n, NB), dtype=torch.long, device=v.device).scatter_reduce(1, b, t, "amax")
    return torch.stack([v[..., 0].gather(1, first), red(v[..., 1], "amax", -1e30), red(v[..., 2], "amin", 1e30),
                        v[..., 3].gather(1, last), red(v[..., 4], "sum", 0.), red(v[..., 5], "sum", 0.)], -1)


UNIFORM = torch.tensor([i * NB // W for i in range(W)])


def warp(n):
    """n random monotone maps of W minutes onto NB buckets, none empty."""
    cut = torch.rand(n, W - 1, device=dev).argsort(1)[:, :NB - 1]
    return F.pad(torch.zeros(n, W - 1, dtype=torch.long, device=dev).scatter_(1, cut, 1), (1, 0)).cumsum(1)


class Encoder(nn.Module):
    def __init__(self, width=96, layers=3):
        super().__init__()
        self.inp, self.pos = nn.Linear(6, width), nn.Parameter(torch.randn(NB, width) * .02)
        l = nn.TransformerEncoderLayer(width, 4, 4 * width, 0., activation="gelu", batch_first=True, norm_first=True)
        self.tr, self.norm = nn.TransformerEncoder(l, layers, enable_nested_tensor=False), nn.LayerNorm(width)
        self.proj = nn.Sequential(nn.Linear(width, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Linear(512, 64))

    def forward(self, v):
        return self.norm(self.tr(self.inp(v) + self.pos)).mean(1)


def opt_of(params, lr, steps, wd=.05, warm=.05):
    o = torch.optim.AdamW(params, lr, weight_decay=wd, fused=True)
    f = lambda i: min((i + 1) / (warm * steps), .5 * (1 + np.cos(np.pi * i / steps)))  # noqa: E731
    return o, torch.optim.lr_scheduler.LambdaLR(o, f)


def train_encoder(D, steps, bs=1024):
    torch.manual_seed(0)
    E, sig = Encoder().to(dev), SIGReg().to(dev)
    o, sc = opt_of(E.parameters(), 5e-4, steps)
    run = []
    for i in range(1, steps + 1):
        r = D.rows[torch.randint(D.nr, (bs,), device=dev)]
        t = torch.randint(0, 390 - W + 1, (bs, 1), device=dev) + torch.arange(W, device=dev)
        v = D.B[r[:, :1], r[:, 1:], t]
        v = v[torch.isfinite(v[:, 0, 3])]
        x = torch.cat([norm_views(bucket(v, warp(len(v)))) for _ in range(2)])
        with amp():
            z = E.proj(E(x))
        z = z.float().view(2, len(v), -1)
        inv, sg = (z - z.mean(0)).square().mean(), sig(z)
        o.zero_grad(); (.95 * inv + .05 * sg).backward(); o.step(); sc.step()
        run.append(torch.stack([inv, sg]).detach())
        if i % (steps // 5) == 0:
            log(f"  encoder {i}/{steps} invariance {torch.stack(run)[:, 0].mean():.4f} sigreg {torch.stack(run)[:, 1].mean():.3f}")
            run = []
    return E.eval()


@torch.no_grad()
def encode(D, E, copy, lo, hi, pca=None):
    """(days, S, NW, K) float16 whitened latents and (days, S, NW) which exist. pca None: fit it, return it too."""
    def h_of(d):
        v, ok = D.views(d, copy)
        x = norm_views(bucket(v.nan_to_num(1.).reshape(-1, W, 6), UNIFORM.to(dev).expand(D.S * NW, W)))
        with amp():
            return E(x).float().view(D.S, NW, -1), ok
    if pca is None:
        x = torch.cat([h[ok & D.elig[d][:, None]] for d in range(lo, hi, 5) for h, ok in [h_of(d)]]).double()
        mu = x.mean(0)
        lam, U = torch.linalg.eigh((x - mu).T @ (x - mu) / len(x))
        lam, U = lam.flip(0), U.flip(1)
        log(f"  latent: {float(lam.sum() ** 2 / lam.square().sum()):.1f} effective directions; the first {K} hold "
            f"{float(lam[:K].sum() / lam.sum()):.3f} of the variance")
        return mu.float(), (U[:, :K] / lam[:K].clamp_min(1e-10).sqrt()).float()
    Z = torch.zeros(hi - lo, D.S, NW, K, dtype=torch.float16, device=dev)
    ok = torch.zeros(hi - lo, D.S, NW, dtype=torch.bool, device=dev)
    for d in range(lo, hi):
        h, k = h_of(d)
        Z[d - lo], ok[d - lo] = ((h - pca[0]) @ pca[1]).clamp(-20, 20).half(), k
    return Z, ok


# ---------------------------------------------------------------- the transformer
def predictor(out=K):
    p = Predictor(d=out, width=192, layers=3, heads=4, max_len=NW * (BACK + 1), drop=.1, d_in=K, missing=True)
    # a plain output MLP: the repo's has a BatchNorm, whose statistics would depend on how a batch is cut into chunks
    p.out = nn.Sequential(nn.Linear(192, 512), nn.GELU(), nn.Linear(512, out))
    return p.to(dev)


def sequence(Z, ok, d, s):
    """The views of days d-BACK..d (indices into Z) of stocks s, oldest first; days before Z: missing."""
    x, m = [], []
    for b in range(BACK, -1, -1):
        i = d - b
        k = ok[i.clamp_min(0), s] & (i >= 0)[:, None]
        x.append(Z[i.clamp_min(0), s].float() * k[..., None]), m.append(~k)
    return torch.cat(x, 1), torch.cat(m, 1)


def hidden(P, x, m):
    """The normed last hidden state at the day's own NW positions."""
    T = x.shape[1]
    h = torch.where(m[..., None], P.miss, P.inp(x)) + P.pos[:T]
    mask = torch.triu(torch.full((T, T), float("-inf"), device=dev), 1)
    return P.norm(P.tr(h, mask=mask, is_causal=True)[:, -NW:])


def train_seq(D, enc, pca, seed, kind, passes):
    """kind wm: MSE on the next latent. fr: RankNet on the next window's return, 128 stocks of a day a cell."""
    torch.manual_seed(seed)
    P = predictor()
    head = nn.Linear(K, 1).to(dev)
    per = D.nr // 1024
    o, sc = opt_of([*P.parameters(), *head.parameters()], 5e-4, per * passes)
    for ep in range(passes):
        Z, ok = encode(D, enc, ep % (W - 1), 0, D.ntr, pca)
        if kind == "fr":
            y, _, _, yo = D.trades(ep % (W - 1), 0, D.ntr)
        P.train(); run = []
        perm = torch.randperm(D.nr, device=dev)
        for i in range(per):
            if kind == "wm":
                r = perm[i * 1024:(i + 1) * 1024]
            else:
                d = torch.randint(BACK, D.ntr, (8,), device=dev)
                r = torch.cat([D.off[q] + torch.randperm(int(D.off[q + 1] - D.off[q]), device=dev)[:128]
                               for q in d.tolist() if D.off[q + 1] > D.off[q]])
            d, s = D.rows[r].unbind(1)
            x, m = sequence(Z, ok, d, s)
            with amp():
                h = hidden(P, x, m)
                f = P.out(h.reshape(-1, h.shape[-1])).view(len(r), NW, K)
            f = f.float()
            if kind == "wm":
                g = ~m[:, -NW + 1:]
                loss = ((f[:, :-1] - x[:, -NW + 1:]).square().mean(-1) * g).sum() / g.sum()
            else:
                p, day = head(f)[:, V0 - 1:-1, 0], d.unsqueeze(1).expand(-1, NT)
                w = torch.randint(NT, (4,), device=dev)                    # four windows of each day a step
                g = yo[r][:, w]
                loss = rank_loss(p[:, w][g], y[r][:, w][g], (day[:, w] * NT + w)[g])
            o.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(P.parameters(), 1.); o.step(); sc.step()
            run.append(loss.detach())
        log(f"  {kind} seed {seed} pass {ep + 1}/{passes} loss {torch.stack(run).mean():.4f}")
    return P.eval()


@torch.no_grad()
def features(D, enc, pca, P, kind, copy, lo, hi, basis=None):
    """What the head reads of the rows of days lo..hi, (rows, NT, K): the forecast (wm) or the first K principal
    coordinates of the hidden state (fr)."""
    base = max(lo - BACK, 0)
    Z, ok = encode(D, enc, copy, base, hi, pca)
    out = []
    a, b = int(D.off[lo]), int(D.off[hi])
    for q in range(a, b, 4096):
        d, s = D.rows[q:min(q + 4096, b)].unbind(1)
        with amp():
            h = hidden(P, *sequence(Z, ok, d - base, s))[:, V0 - 1:-1]
            f = P.out(h.reshape(-1, h.shape[-1])).view(len(d), NT, K) if kind == "wm" else h
        out.append(f.half() if basis is None else ((f.float() - basis[0]) @ basis[1]).half())
    return torch.cat(out)


# ---------------------------------------------------------------- the policy head
class Set:
    """Decisions of days lo..hi on some copies: features (cell-demeaned, standardised), trades, side inputs."""

    def __init__(self, D, copies, lo, hi, feat, stat=None):
        a, b = int(D.off[lo]), int(D.off[hi])
        self.n, self.nd = b - a, hi - lo
        self.day = D.rows[a:b, 0] - lo
        self.off = (D.off[lo:hi + 1] - a).tolist()
        cell = self.day[:, None] * NT + torch.arange(NT, device=dev)
        self.x, tr = [], []
        for c in copies:
            y, cost, vol, ok = D.trades(c, lo, hi)
            x = feat(c, lo, hi).float()
            if stat is None:
                g = x[ok][::7]
                stat = {"m": g.mean(0), "s": g.std(0).clamp_min(1e-6)}
            x = ((x - stat["m"]) / stat["s"]).clamp(-10, 10) * ok[..., None]
            n = torch.zeros(self.nd * NT, device=dev).index_add_(0, cell[ok], torch.ones(int(ok.sum()), device=dev))
            m = torch.zeros(self.nd * NT, x.shape[-1], device=dev).index_add_(0, cell[ok], x[ok])
            self.x.append(((x - (m / n.clamp_min(1)[:, None])[cell]) * ok[..., None]).half())
            tr.append((y, cost, vol, ok))
        self.cell = cell
        self.y, self.cost, self.vol, self.ok = (torch.stack(t) for t in zip(*tr))
        if "lc" not in stat:
            g = self.ok
            lc, lv = self.cost.log(), self.vol.log()
            stat |= {"lc": (lc[g].mean(), lc[g].std()), "lv": (lv[g].mean(), lv[g].std()), "med": self.vol[g].median()}
        self.stat = stat
        tod = (torch.arange(NT, device=dev) / NT).expand(self.y.shape)
        z = lambda v, k: ((v.log() - stat[k][0]) / stat[k][1]).nan_to_num(0)  # noqa: E731
        self.side = torch.stack([z(self.cost, "lc"), z(self.vol, "lv"), tod, tod * tod], -1)
        self.rv = (self.vol / stat["med"]).clamp(.1, 10)

    def pnl(self, w, c, r, efq):
        """(sizes of the rows r on copy c) -> their window profits (rows' cells summed)."""
        y, cost, ok = self.y[c, r], self.cost[c, r].nan_to_num(0), self.ok[c, r]
        x = (w * y - efq * cost * w.abs()) * ok
        return torch.zeros(self.nd * NT, device=dev, dtype=x.dtype).index_add_(0, self.cell[r].reshape(-1), x.reshape(-1))


def size(model, S, c, r, efq):
    x = S.x[c][r].float()
    n = x.shape[:2]
    return model(x.reshape(-1, x.shape[-1]), S.side[c, r].reshape(-1, 4), efq, S.rv[c, r].reshape(-1)).view(n)


def ridge(S):
    k = S.x[0].shape[-1]
    G, b, n = torch.zeros(k, k, dtype=torch.float64, device=dev), torch.zeros(k, dtype=torch.float64, device=dev), 0
    for c, x in enumerate(S.x):
        g = S.ok[c]
        r, cn = ranks(S.y[c][g], S.cell[g])
        t = 2 ** .5 * torch.erfinv((2 * (r.double() + .5) / cn - 1).cpu()).to(dev)   # (cu128 cannot compile it for a GB10)
        xo = x[g].double()
        G, b, n = G + xo.T @ xo, b + xo.T @ t, n + len(xo)
    return torch.linalg.solve(G + .01 * n * torch.eye(k, dtype=torch.float64, device=dev), b).float()


def new_head(S, coef, seed):
    torch.manual_seed(1000 + seed)
    p = S.x[0].float() @ coef
    P0 = S.pnl(p / S.rv[0], 0, slice(None), 0.)
    return Decoder(len(coef), coef, 256, True, float(P0.mean() / P0.var()), float(p[S.ok[0]].std())).to(dev)


def neg_sharpe(P):
    return -P.mean() / P.std()


def train_head(S, efq, seed, steps, days=64):
    m = new_head(S, ridge(S), seed)
    o = torch.optim.Adam(m.parameters(), 1e-3)
    sc = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
    g = np.random.default_rng(seed)
    days = min(days, S.nd // 2)
    for i in range(steps):
        ds = np.sort(g.choice(S.nd, days, replace=False))
        c = int(g.integers(len(S.x)))
        r = torch.cat([torch.arange(S.off[d], S.off[d + 1], device=dev) for d in ds])
        e = efq * min(1., i / (.1 * steps))
        P = S.pnl(size(m, S, c, r, e), c, r, e)
        have = torch.zeros(S.nd, dtype=torch.bool, device=dev)
        have[torch.from_numpy(ds).to(dev)] = True
        loss = neg_sharpe(P.view(S.nd, NT)[have])
        o.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); o.step(); sc.step()
    return m.eval()


@torch.no_grad()
def grade(w, S, efq, R):
    """w (rows, NT) on copy 0. With the paper's minimum position: a size under R is no trade."""
    out = {}
    for name, u in (("all", w), ("min", w * (w.abs() >= R))):
        u = (u * S.ok[0]).double()
        P = S.pnl(u, 0, slice(None), efq)
        d = P.view(S.nd, NT).sum(1)
        d = d[torch.tensor([S.off[i + 1] > S.off[i] for i in range(S.nd)], device=dev)]
        a = float(u.abs().sum()) or 1.
        sd = lambda v: float(v.mean() / v.std()) if float(v.std()) > 0 else 0.  # noqa: E731
        g = float((u * S.y[0]).sum()) / a
        out[name] = {"sharpe": sd(P) * YEAR, "sharpe_day": sd(d) * 252 ** .5, "t_day": sd(d) * len(d) ** .5, "gross_bp": g,
                     "cost_bp": float(efq * (S.cost[0].nan_to_num(0) * u.abs()).sum()) / a,
                     "traded": float((u != 0).sum() / S.ok[0].sum()), "pnl_day": (d / a * len(d)).tolist()}
        out[name]["net_bp"] = g - out[name]["cost_bp"]
    return out


@torch.no_grad()
def ic(p, S):
    """The mean within-window rank correlation of a score with the return, copy 0."""
    g = S.ok[0]
    c = S.cell[g]
    a, b = (ranks(v[g], c) for v in (p, S.y[0]))
    n = a[1].double()
    x, y = a[0] - (n - 1) / 2, b[0] - (n - 1) / 2
    s = lambda v: torch.zeros(S.nd * NT, dtype=torch.float64, device=dev).index_add_(0, c, v.double())  # noqa: E731
    r = s(x * y) / (s(x * x) * s(y * y)).sqrt()
    r = r[torch.isfinite(r)]
    return float(r.mean()), float(r.mean() / r.std() * len(r) ** .5)


def heads(D, name, seed, feat, a, res):
    tr = Set(D, range(a.head_copies), BACK, D.ntr, feat)
    te = Set(D, [0], D.ntr, D.D, feat, tr.stat)
    coef = ridge(tr)
    r = {"ic": ic(te.x[0].float() @ coef, te), "ic_train": ic(tr.x[0].float() @ coef, tr)}
    for efq in a.efq:
        m = train_head(tr, efq, seed, a.head_steps)
        with torch.no_grad():
            f = lambda S: torch.cat([size(m, S, 0, slice(q, q + 65536), efq) for q in range(0, S.n, 65536)])  # noqa: E731
            wtr, wte = f(tr) * tr.ok[0], f(te) * te.ok[0]
            R = float(wtr[tr.ok[0]].square().mean().sqrt())
            r[f"efq{efq}"] = {"test": grade(wte, te, efq, R), "train": grade(wtr, tr, efq, R)}
            np.save(a.out / f"w_{name}_s{seed}_efq{efq}.npy", (wte / R).half().cpu().numpy())
    res[f"{name}_s{seed}"] = r
    show(name, seed, r)
    if name == "simple" and seed == 0:
        np.savez(a.out / "test.npz", y=te.y[0].cpu(), cost=te.cost[0].cpu(), ok=te.ok[0].cpu(), day=te.day.cpu(),
                 days=D.days[D.ntr:], stock=D.stocks[D.rows[D.nr:, 1].cpu().numpy()])


def show(name, seed, r):
    log(f"== {name} seed {seed}: IC {r['ic'][0]:.4f} (t {r['ic'][1]:.1f}), in sample {r['ic_train'][0]:.4f}" if "ic" in r else f"== {name} seed {seed}")
    for k, v in r.items():
        if k.startswith("efq"):
            t, tr = v["test"]["min"], v["train"]["min"]
            log(f"   {k}: net Sharpe {t['sharpe']:.2f} (day {t['sharpe_day']:.2f}, t {t['t_day']:.1f}; every size {v['test']['all']['sharpe']:.2f}) "
                f"traded {t['traded']:.3f} gross {t['gross_bp']:.2f} cost {t['cost_bp']:.2f} bp | in sample {tr['sharpe']:.2f}")


def supervised(D, enc, pca, seed, a, res):
    """The transformer and the head end to end: 16 days x up to 384 stocks a step, cost ramped over half the run."""
    zero = lambda c, lo, hi: torch.zeros(int(D.off[hi] - D.off[lo]), NT, 1, device=dev)  # noqa: E731
    for efq in a.sup_efq:
        torch.manual_seed(seed)
        P = predictor()
        m = Decoder(K, torch.zeros(K, device=dev), 256, False, 1., 1.).to(dev)
        with torch.no_grad():
            m.lin.weight.normal_(0, K ** -.5)
        bd, ns = 16, 384
        per = max(D.nr // (bd * ns), 1)
        o, sc = opt_of([{"params": P.parameters()}, {"params": m.parameters(), "lr": 1e-3}], 2.5e-4, per * a.sup_passes)
        g, i, stat = np.random.default_rng(seed), 0, None

        def run(S, Z, ok, base, lo, r, e):
            d, s = D.rows[r + int(D.off[lo])].unbind(1)
            with amp():
                h = hidden(P, *sequence(Z, ok, d - base, s))[:, V0 - 1:-1]
                f = P.out(h.reshape(-1, h.shape[-1]))
            return m(f.float(), S.side[0, r].reshape(-1, 4), e, S.rv[0, r].reshape(-1)).view(len(r), NT)
        for ep in range(a.sup_passes):
            c = ep % (W - 1)
            Z, ok = encode(D, enc, c, 0, D.ntr, pca)
            S = Set(D, [c], BACK, D.ntr, zero, stat)
            stat = S.stat
            full = [d for d in range(S.nd) if S.off[d + 1] > S.off[d]]
            P.train(); tot = []
            for _ in range(per):
                ds = np.sort(g.choice(full, bd, replace=False))
                r = torch.cat([S.off[d] + torch.randperm(S.off[d + 1] - S.off[d], device=dev)[:ns] for d in ds])
                e = efq * min(1., i / (.5 * per * a.sup_passes))
                # the exact gradient in chunks: the sizes without a graph, d loss / d size, then each chunk again
                # under the same dropout masks
                ch, st, w = r.split(1024), [], []
                with torch.no_grad():
                    for q in ch:
                        st.append(torch.cuda.get_rng_state()), w.append(run(S, Z, ok, 0, BACK, q, e))
                    after = torch.cuda.get_rng_state()
                w = torch.cat(w).requires_grad_()
                loss = neg_sharpe(S.pnl(w, 0, r, e).view(S.nd, NT)[torch.from_numpy(ds).to(dev)])
                gw = torch.autograd.grad(loss, w)[0].split(1024)
                o.zero_grad()
                for q, u, k in zip(ch, st, gw):
                    torch.cuda.set_rng_state(u)
                    run(S, Z, ok, 0, BACK, q, e).backward(k)
                torch.cuda.set_rng_state(after)
                nn.utils.clip_grad_norm_([*P.parameters(), *m.parameters()], 1.); o.step(); sc.step()
                i += 1; tot.append(loss.detach())
            log(f"  sup efq{efq} seed {seed} pass {ep + 1}/{a.sup_passes} batch Sharpe {-torch.stack(tot).mean() * YEAR:.2f}")
        P.eval()
        with torch.no_grad():
            def sizes(lo, hi):
                base = max(lo - BACK, 0)
                Z, ok = encode(D, enc, 0, base, hi, pca)
                S = Set(D, [0], lo, hi, zero, stat)
                return S, torch.cat([run(S, Z, ok, base, lo, torch.arange(q, min(q + 4096, S.n), device=dev), efq)
                                     for q in range(0, S.n, 4096)]) * S.ok[0]
            Str, wtr = sizes(BACK, D.ntr)
            Ste, wte = sizes(D.ntr, D.D)
            R = float(wtr[Str.ok[0]].square().mean().sqrt())
            r = res.setdefault(f"sup_s{seed}", {})
            r[f"efq{efq}"] = {"test": grade(wte, Ste, efq, R), "train": grade(wtr, Str, efq, R)}
            np.save(a.out / f"w_sup_s{seed}_efq{efq}.npy", (wte / R).half().cpu().numpy())
    show("sup", seed, res[f"sup_s{seed}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", choices=FOLDS, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", default=["simple", "wm", "fr", "sup"])
    ap.add_argument("--efq", type=float, nargs="+", default=[0., .5], help="shares of the quoted spread paid")
    ap.add_argument("--sup-efq", type=float, nargs="+", default=[.5])
    ap.add_argument("--enc-steps", type=int, default=8000)
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--fr-passes", type=int, default=8)
    ap.add_argument("--sup-passes", type=int, default=8)
    ap.add_argument("--head-copies", type=int, default=4)
    ap.add_argument("--head-steps", type=int, default=500)
    ap.add_argument("--train-days", type=int, help="the last so many training days alone (a smoke test)")
    ap.add_argument("--gpu-share", type=float, default=.14)
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.gpu_share)
    torch.set_float32_matmul_precision("high")
    a.out = BARS / "runs" / (a.fold + a.name)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / "result.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    D = Data(a.fold, a.train_days)

    def done():
        res["args"] = {k: str(v) for k, v in vars(a).items()}
        f.write_text(json.dumps(res))
        torch.cuda.empty_cache()
        log(f"   peak GPU {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
    if "simple" in a.arms:
        for s in a.seeds:
            heads(D, "simple", s, D.simple, a, res)
        done()
    if set(a.arms) - {"simple"}:
        if (a.out / "encoder.pt").exists():
            enc = Encoder().to(dev)
            enc.load_state_dict(torch.load(a.out / "encoder.pt"))
            enc.eval()
        else:
            enc = train_encoder(D, a.enc_steps)
            torch.save(enc.state_dict(), a.out / "encoder.pt")
        pca = encode(D, enc, 0, 0, D.ntr)
    for s in a.seeds:
        for kind in [k for k in ("wm", "fr") if k in a.arms]:
            ck = a.out / f"{kind}_s{s}.pt"                                 # a finished model is read back, not retrained
            if ck.exists():
                P = predictor()
                P.load_state_dict(torch.load(ck))
                P.eval()
                log(f"  {kind} seed {s}: {ck.name} is there")
            else:
                P = train_seq(D, enc, pca, s, kind, a.passes if kind == "wm" else a.fr_passes)
                torch.save(P.state_dict(), ck)
            torch.cuda.empty_cache()
            basis = None
            if kind == "fr":
                h = features(D, enc, pca, P, kind, 0, BACK, D.ntr).flatten(0, 1)[::11].double()
                mu = h.mean(0)
                lam, U = torch.linalg.eigh((h - mu).T @ (h - mu) / len(h))
                basis = mu.float(), (U.flip(1)[:, :K] / lam.flip(0)[:K].clamp_min(1e-10).sqrt()).float()
            heads(D, kind, s, lambda c, lo, hi: features(D, enc, pca, P, kind, c, lo, hi, basis), a, res)
            done()
        if "sup" in a.arms:
            supervised(D, enc, pca, s, a, res)
            done()


if __name__ == "__main__":
    main()

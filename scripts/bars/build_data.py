"""One-minute bars -> the arrays the bar-based models read (scripts/bars/README.md).

    python scripts/bars/build_data.py --cache <alpaca_1m> --meta meta.csv --spreads spreads.csv

--cache     <ticker>/<yyyy-mm>.parquet: ts (epoch s, UTC), open, high, low, close, volume, trades
--meta      ticker,sector: a ticker with a real sector is a stock ('' / ETF / Unknown: not)
--spreads   symbol,date,n,sp,sp_mean,mid: a stock-day's median quoted spread (bp), from order_book_snapshots

THE UNIVERSE is the stocks cached for EVERY month of --months. A month can be in the cache BECAUSE the stock gapped in
it, so "cached this month" knows the month's moves; "cached in all of them" does not (it does need the stock to be
alive at the end: survivorship, stated in the README).

Writes DATA/bars/: bars.npy (S, D, 390, 6) float32 -- open, high, low, close carried forward through minutes without a
trade (NaN before the day's first), volume, trades (0 there); daily.npz -- tickers, days, and per stock-day, from
EARLIER days only: elig, half (the modelled quoted half-spread, bp).
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from causal_fwm import paths  # noqa: E402

OUT = paths.DATA / "bars"
M = 390
COLS = ["open", "high", "low", "close", "volume", "trades"]


def read(cache, t, months):
    d = pd.concat([pd.read_parquet(f"{cache}/{t}/{m}.parquet", columns=["ts", *COLS]) for m in months])
    et = pd.to_datetime(d.ts, unit="s", utc=True).dt.tz_convert("America/New_York")
    k = (et.dt.hour * 60 + et.dt.minute - 570).to_numpy()
    day = et.dt.tz_localize(None).to_numpy().astype("datetime64[D]")
    ok = (k >= 0) & (k < M)
    return day[ok], k[ok], d[COLS].to_numpy(np.float32)[ok]


def one(a):
    cache, i, t, months, days, shape = a
    day, k, x = read(cache, t, months)
    j = np.searchsorted(days, day).clip(max=len(days) - 1)
    ok = days[j] == day
    out = np.full(shape[1:], np.nan, np.float32)
    out[j[ok], k[ok]] = x[ok]
    has = np.isfinite(out[..., 3])
    out[..., 4:][~has] = 0
    last = np.maximum.accumulate(np.where(has, np.arange(M), -1), 1)
    c = np.take_along_axis(out[..., 3], last.clip(0), 1)
    fill = ~has & (last >= 0)
    for f in range(4):
        out[..., f][fill] = c[fill]
    np.lib.format.open_memmap(OUT / "bars.npy", "r+")[i] = out
    cl = out[:, -1, 3]
    lr = np.diff(np.log(out[..., 3]), axis=1)
    return cl, np.nansum(out[..., 3] * out[..., 4], 1), has.mean(1), np.nanmean(lr ** 2, 1) ** .5 * 1e4


def trailing(x, n=20):
    """The mean of the n days BEFORE each day; NaN unless all of them are there."""
    c = np.cumsum(np.insert(x, 0, 0, 1), 1)
    out = np.full_like(x, np.nan)
    out[:, n:] = (c[:, n:-1] - c[:, :-n - 1]) / n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--spreads", required=True)
    ap.add_argument("--months", nargs=2, default=["2024-10", "2026-10"])
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    months = [str(m) for m in pd.period_range(*a.months, freq="M")]
    m = pd.read_csv(a.meta, keep_default_na=False, dtype=str)
    stk = sorted({t.removesuffix(".US") for t in m[~m.sector.isin(["", "ETF", "Unknown"])].ticker})
    tick = ["SPY"] + [t for t in stk if all(os.path.exists(f"{a.cache}/{t}/{x}.parquet") for x in months)]
    day, k, _ = read(a.cache, "SPY", months)
    u, n = np.unique(day, return_counts=True)
    days = u[n >= 385]                                              # whole sessions
    shape = (len(tick), len(days), M, 6)
    print(len(tick) - 1, "stocks,", len(days), "whole sessions", days[0], "..", days[-1], "; dropped", u[n < 385], flush=True)
    np.lib.format.open_memmap(OUT / "bars.npy", "w+", np.float32, shape)
    with ProcessPoolExecutor(a.workers) as ex:
        r = list(ex.map(one, [(a.cache, i, t, months, days, shape) for i, t in enumerate(tick)], chunksize=8))
    close, dv, act, vol = (np.stack(v).astype(np.float64) for v in zip(*r))
    dv20, act20, vol20 = trailing(dv), trailing(act), trailing(vol)
    prev = np.full_like(close, np.nan)
    prev[:, 1:] = close[:, :-1]
    elig = (dv20 >= 1e7) & (act20 >= .2) & (prev >= 5) & np.isfinite(vol20)
    elig[0] = False

    # The half-spread: log(quoted spread) of the measured stock-days on log price, dollar volume and volatility. The
    # spreads are of December 2026 (the only ones there are) and the bars end before: the stock's last 20 days.
    s = pd.read_csv(a.spreads, keep_default_na=False, dtype={"symbol": str})
    s = s[(s.n >= 20) & (s.sp > 0)].groupby("symbol")[["sp", "mid"]].median()
    at = {t: i for i, t in enumerate(tick)}
    s = s[[t in at and t != "SPY" for t in s.index]]
    ix = [at[t] for t in s.index]
    f = lambda p, d, v: np.stack([np.ones_like(p), np.log(p), np.log(d), np.log(v)], -1)  # noqa: E731
    X, y = f(s.mid.to_numpy(), dv[ix, -20:].mean(1), vol[ix, -20:].mean(1)), np.log(s.sp.to_numpy())
    good = np.isfinite(X).all(1)
    X, y = X[good], y[good]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(0)
    fold, cv = rng.integers(0, 5, len(y)), np.empty(len(y))
    for q in range(5):
        cv[fold == q] = X[fold == q] @ np.linalg.lstsq(X[fold != q], y[fold != q], rcond=None)[0]
    print(f"spread model: {len(y)} stocks, coef {b.round(3)}, cross-validated R2 {1 - ((y - cv) ** 2).mean() / y.var():.3f}, "
          f"median ratio {np.median(np.exp(y - cv)):.3f}, mean spread {np.exp(y).mean():.2f} vs modelled {np.exp(cv).mean():.2f} bp")
    with np.errstate(all="ignore"):
        sp = np.exp(f(prev, dv20, vol20) @ b)
        sp = np.maximum(sp, 1e4 * .01 / prev)                       # at least one cent
    half = np.where(elig, sp / 2, np.nan).astype(np.float32)
    np.savez(OUT / "daily.npz", tickers=np.array(tick), days=days.astype(str), elig=elig, half=half)
    print("eligible a day:", elig.sum(0)[20::60], "; quoted spread bp, 10/50/90%:", np.nanpercentile(2 * half, [10, 50, 90]).round(2))


if __name__ == "__main__":
    main()

"""The World Model's score for one stock, over HTTP, for the chart. CPU only; reads market data, never writes any.

    python scripts/bars/serve_indicator.py [--port 8795] [--check]

GET /world-model?symbol=NVDA&from=<epoch s>&to=<epoch s>  ->  {info, rows: [{time, end, score, oos}]}

A row is one 15-minute window (09:30 + 15 k minutes, New York): ``score`` was known at ``time``, from the bars BEFORE it,
and is about the stock's return over time .. end less SPY's. The first three windows of a day and the last have none, nor
do half days. ``oos``: after the last day the model was trained on.

Bars: the one-minute cache (--cache), then the trading server's Alpaca bars for what it does not hold yet. Those come
without trade counts: a count is then estimated from the volume (``est`` on the row).
"""
import argparse
import csv
import json
import re
import threading
import time
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

import run as R

R.dev = "cpu"
NY = ZoneInfo("America/New_York")
COLS = ["open", "high", "low", "close", "volume", "trades"]
SYMBOL = re.compile(r"^[A-Z][A-Z0-9.]{0,9}$")
MAX_DAYS = 100
LOCK = threading.Lock()


def holidays():
    with open(R.ROOT / "data" / "market_holidays.csv") as f:
        rows = list(csv.DictReader(f))
    return {r["date"] for r in rows if r["status"] == "closed"}, {r["date"] for r in rows if r["status"] != "closed"}


CLOSED, SHORT = holidays()


TRADED = np.load(R.BARS / "daily.npz")["days"].tolist()      # the whole sessions SPY traded: build_data.py
TRADED_SET = set(TRADED)


def sessions(lo: date, hi: date):
    """Whole trading days lo .. hi (half days left out, as in training). Over the data's span, the days that traded:
    market_holidays.csv follows the BOND market in 2024-2025 (New Year's Eve short, Columbus and Veterans Day closed);
    after it, the file, which has the stock market's days from 2026."""
    d = [lo + timedelta(i) for i in range(max((hi - lo).days + 1, 0))]
    return [x for x in d if (str(x) in TRADED_SET if TRADED[0] <= str(x) <= TRADED[-1] else
                             x.weekday() < 5 and str(x) not in CLOSED and str(x) not in SHORT)]


def open_ts(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, 9, 30, tzinfo=NY).timestamp())


class Bars:
    def __init__(self, cache, server):
        self.cache, self.server = Path(cache), server

    def cached(self, sym, days):
        out = []
        for m in sorted({str(d)[:7] for d in days}):
            f = self.cache / sym / f"{m}.parquet"
            if f.is_file():
                out.append(pd.read_parquet(f, columns=["ts", *COLS]))
        return pd.concat(out) if out else pd.DataFrame(columns=["ts", *COLS])

    def live(self, sym, since: int):
        q = urllib.parse.urlencode({"timeframe": "1m", "limit": 5000, "source": "alpaca"})
        with urllib.request.urlopen(f"{self.server}/bars/{sym}?{q}", timeout=15) as r:
            d = json.load(r)
        if not d:
            return pd.DataFrame(columns=["ts", *COLS])
        x = pd.DataFrame(d).rename(columns={"trade_count": "trades"})
        x["ts"] = pd.to_datetime(x.timestamp, utc=True).map(lambda t: int(t.timestamp()))
        return x[x.ts > since][["ts", *COLS]]

    def grid(self, sym, days, now):
        """(D, 390, 6) as build_data.py makes it, the last minute traded in each day (-1: none), estimated counts."""
        x = self.cached(sym, days)
        last = int(x.ts.max()) if len(x) else 0
        if days and min(now, open_ts(days[-1]) + 390 * 60) - 60 > last:
            try:
                x = pd.concat([x, self.live(sym, last)])
            except OSError as e:                             # the cache alone still draws everything it covers
                print("live bars:", e, flush=True)
        x = x[x.ts + 60 <= now].drop_duplicates("ts").sort_values("ts")         # closed minutes only
        ts, v = x.ts.to_numpy(np.int64), x[COLS].to_numpy(np.float32)
        est = (v[:, 5] <= 0) & (v[:, 4] > 0)
        v[est, 5] = estimate_trades(v[est, 4])
        out, end, guess = np.full((len(days), 390, 6), np.nan, np.float32), np.full(len(days), -1), np.zeros(len(days), bool)
        for i, d in enumerate(days):
            o = open_ts(d)
            a, b = np.searchsorted(ts, [o, o + 390 * 60])
            if a == b:
                continue
            k = (ts[a:b] - o) // 60
            out[i, k] = v[a:b]
            guess[i], end[i] = est[a:b].any(), k[-1]
            has = np.isfinite(out[i, :, 3])
            out[i, ~has, 4:] = 0
            j = np.maximum.accumulate(np.where(has, np.arange(390), -1))
            fill = ~has & (j >= 0)
            out[i, fill, :4] = out[i, j[fill], 3][:, None]
        return out, end, guess


def estimate_trades(vol):
    return np.maximum(1., (vol / 100.) ** .8)               # each view is normalised by itself: only the shape counts


class Model:
    def __init__(self, path):
        c = torch.load(path, map_location="cpu")
        self.E, self.P, self.c, self.info = R.Encoder().eval(), R.predictor().eval(), c, c["info"]
        self.E.load_state_dict(c["encoder"])
        self.P.load_state_dict(c["wm"])

    @torch.no_grad()
    def score(self, grid, shift, use):
        """(D, 390, 6), each day's first minute, days to score -> (len(use), 22): windows 3 .. 24 from the days before too."""
        D = len(grid)
        g = torch.from_numpy(grid)
        v = torch.stack([g[i, s:s + 375].reshape(25, 15, 6) for i, s in enumerate(shift)])
        ok = torch.isfinite(v[:, :, 0, 3])
        x = R.norm_views(R.bucket(v.nan_to_num(1.).reshape(-1, 15, 6), R.UNIFORM.expand(D * 25, 15)))
        h = torch.cat([self.E(q) for q in x.split(4096)]).view(D, 25, -1)
        Z = ((h - self.c["pca"][0]) @ self.c["pca"][1]).clamp(-20, 20)[:, None]
        d = torch.as_tensor(use)
        h = R.hidden(self.P, *R.sequence(Z, ok[:, None], d, torch.zeros_like(d)))[:, 2:-1]
        f = self.P.out(h)
        return (((f - self.c["m"]) / self.c["s"]).clamp(-10, 10) @ self.c["coef"] - self.c["tod"]) / self.c["sd"]


def rows(model, bars, sym, lo, hi, now):
    hi = min(hi, now)
    a, b = (datetime.fromtimestamp(t, NY).date() for t in (max(lo, hi - MAX_DAYS * 86400), hi))
    want = sessions(a, b)
    if not want:
        return []
    days = sessions(a - timedelta(10), b)                    # and the two sessions before the first
    grid, end, guess = bars.grid(sym, days, now)
    use = [i for i in range(len(days)) if days[i] >= a and end[i] >= 0]
    if not use:
        return []
    z = model.score(grid, [0] * len(days), use).numpy()
    out = []
    for n, i in enumerate(use):
        o = open_ts(days[i])
        for v in range(3, 25):
            t = o + v * 900
            # known only once the window before is over; nothing traded in it (a halt, or bars not here yet): no score
            if t > now or not np.isfinite(grid[i, (v - 3) * 15, 3]) or end[i] < 15 * (v - 1) or grid[i, 15 * (v - 1):15 * v, 4].sum() <= 0:
                continue
            if days[i] == datetime.fromtimestamp(now, NY).date() and end[i] < 15 * v - 3:
                continue                                      # today's feed is behind: the window's bars are not all in
            if lo <= t + 899 and t <= hi:
                out.append({"time": t, "end": t + 900, "score": round(float(z[n, v - 3]), 3),
                            "oos": str(days[i]) > model.info["trained_to"], "est": bool(guess[i])})
    return out


def check(model, bars):
    """The scores of export_indicator.py's reference stock-days again, from the raw files; then with estimated counts."""
    ref = json.loads((R.BARS / "indicator_ref.json").read_text())
    worst, a, b = 0., [], []
    for r in ref:
        d = date.fromisoformat(r["day"])
        days = sessions(d - timedelta(10), d)[-3:]
        g, *_ = bars.grid(r["ticker"], days, int(time.time()))
        ok = np.array(r["ok"])
        z = model.score(g, r["shift"], [2]).numpy()[0]
        worst = max(worst, np.abs(z - r["score"])[ok].max())
        g[..., 5] = np.where(g[..., 5] > 0, estimate_trades(g[..., 4]), 0)
        a += z[ok].tolist()
        b += model.score(g, r["shift"], [2]).numpy()[0][ok].tolist()
    print(f"{len(ref)} stock-days: largest difference from the GPU run {worst:.3f} (scores have sd 1); "
          f"estimated against real trade counts: correlation {np.corrcoef(a, b)[0, 1]:.3f}, "
          f"same sign {np.mean(np.sign(a) == np.sign(b)):.3f}, same sign where |score| > 1 {np.mean((np.sign(a) == np.sign(b))[np.abs(a) > 1]):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8795)
    ap.add_argument("--cache", default="/home/greg/git/rustish/trading-platform/data/alpaca_1m")
    ap.add_argument("--server", default="http://127.0.0.1:8788")
    ap.add_argument("--model", default=str(R.BARS / "indicator.pt"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(4)
    model, bars = Model(a.model), Bars(a.cache, a.server)
    if a.check:
        return check(model, bars)
    memo = {}

    class H(BaseHTTPRequestHandler):
        def reply(self, code, body):
            b = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            if u.path != "/world-model":
                return self.reply(404, {"error": "not found"})
            q = dict(urllib.parse.parse_qsl(u.query))
            sym, now = q.get("symbol", "").upper(), int(time.time())
            try:
                lo, hi = int(q["from"]), int(q.get("to", now))
            except (KeyError, ValueError):
                return self.reply(400, {"error": "from / to: epoch seconds"})
            if not SYMBOL.match(sym):
                return self.reply(400, {"error": "bad symbol"})
            key = (sym, lo, hi)
            with LOCK:                                        # one at a time: a chart asks once a window
                hit = memo.get(key)
                if not hit or now - hit[0] > 20:
                    try:
                        hit = (now, rows(model, bars, sym, lo, hi, now))
                    except Exception as e:  # noqa: BLE001
                        print(sym, repr(e), flush=True)
                        return self.reply(500, {"error": "scoring failed"})
                    if len(memo) > 200:
                        memo.clear()
                    memo[key] = hit
            self.reply(200, {"info": model.info, "rows": hit[1]})

        def log_message(self, *_):
            pass

    print(f"world model on 127.0.0.1:{a.port}, trained to {model.info['trained_to']}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()

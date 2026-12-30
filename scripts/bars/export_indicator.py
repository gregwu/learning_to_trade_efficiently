"""The World Model as one number a stock and 15 minutes, for a chart (serve_indicator.py reads what this writes).

    python scripts/bars/export_indicator.py --fold test1 --seed 0

The score is the policy head's starting point: a ridge of the next window's SPY-hedged return on the World Model's
forecast latent. The head compares a stock with every other stock in the same window; a chart has one stock, so the
training years' mean of each time of day stands in for the others. Scaled by its training spread and reported with what
it was worth on the fold's test days, which the model never saw.
"""
import argparse
import json

import numpy as np
import torch

import run as R


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", default="test1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(.2)
    o = R.BARS / "runs" / a.fold
    D = R.Data(a.fold)
    E = R.Encoder().cuda()
    E.load_state_dict(torch.load(o / "encoder.pt"))
    E.eval()
    P = R.predictor()
    P.load_state_dict(torch.load(o / f"wm_s{a.seed}.pt"))
    P.eval()
    pca = R.encode(D, E, 0, 0, D.ntr)                      # what the run itself computed: deterministic
    feat = lambda c, lo, hi: R.features(D, E, pca, P, "wm", c, lo, hi)  # noqa: E731
    S = R.Set(D, [0], R.BACK, D.ntr, feat)
    coef, m, s = R.ridge(S), S.stat["m"], S.stat["s"]
    raw = lambda f: ((f.float() - m) / s).clamp(-10, 10) @ coef  # noqa: E731
    p, ok, y = raw(feat(0, R.BACK, D.ntr)), S.ok[0], S.y[0].clamp(-500, 500)
    tod = (p * ok).sum(0) / ok.sum(0)
    p = p - tod
    sd = p[ok].std()
    z = p / sd
    slope = float((z[ok] * y[ok]).mean() / z[ok].square().mean())
    te = R.Set(D, [0], D.ntr, D.D, feat, S.stat)
    zt, ot, yt = (raw(feat(0, D.ntr, D.D)) - tod) / sd, te.ok[0], te.y[0]
    ic = R.ic(zt, te)
    q = []
    for lo, hi in ((-9e9, -2), (-2, -1), (-1, 0), (0, 1), (1, 2), (2, 9e9)):
        g = ot & (zt >= lo) & (zt < hi) & (yt != 0)
        v = yt[g]
        q.append({"score": [max(lo, -99), min(hi, 99)], "n": int(g.sum()), "share": float(g.sum() / ot.sum()),
                  "mean_bp": float(v.mean()), "up": float((v > 0).float().mean())})
        print(q[-1])
    right = ((zt * yt)[ot & (yt != 0)] > 0).float().mean()
    info = {"fold": a.fold, "seed": a.seed, "trained_to": str(D.days[D.ntr - 1]), "tested": [str(D.days[D.ntr]), str(D.days[-1])],
            "slope_bp": slope, "ic": ic[0], "ic_t": ic[1], "right": float(right), "buckets": q,
            "abs_move_bp": float(yt[ot].abs().mean()), "half_spread_cost_bp": float(.5 * te.cost[0][ot].nanmean())}
    print({k: v for k, v in info.items() if k != "buckets"})
    torch.save({"encoder": E.cpu().state_dict(), "wm": P.cpu().state_dict(), "pca": [t.cpu() for t in pca],
                "m": m.cpu(), "s": s.cpu(), "coef": coef.cpu(), "tod": tod.cpu(), "sd": sd.cpu(), "info": info}, R.BARS / "indicator.pt")
    # a reference for the server: the scores of a few stock-days as computed here
    t = np.load(R.BARS / "daily.npz")["tickers"]
    sh = D.shift[0]
    ref = []
    for r in torch.randperm(len(zt), generator=torch.Generator().manual_seed(1))[:12].tolist():
        d, i = D.rows[D.nr + r].tolist()
        ref.append({"ticker": str(t[D.stocks[i]]), "day": str(D.days[d]), "shift": [int(sh[k]) for k in (d - 2, d - 1, d)],
                    "score": [round(float(v), 4) for v in zt[r]], "ok": ot[r].tolist()})
    (R.BARS / "indicator_ref.json").write_text(json.dumps(ref))


if __name__ == "__main__":
    main()

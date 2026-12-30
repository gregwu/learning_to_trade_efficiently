"""The test folds of scripts/bars/run.py side by side.

    python scripts/bars/report.py [--folds test1 test2]

per seed: the mean over folds and seeds of each model's own net Sharpe, as the paper reports. portfolio: the seeds'
sizes averaged (each over its own training rms, under the minimum position), the folds joined; its interval resamples
whole days. "charged" is the share of the quoted spread paid; a head trained at one share is graded at all of them.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from causal_fwm import paths  # noqa: E402

RUNS, YEAR = paths.DATA / "bars" / "runs", (252 * 22) ** .5


def windows(w, t, efq):
    """(days, 22) profits of the sizes w (rows, 22)."""
    x = (w * t["y"] - efq * np.nan_to_num(t["cost"]) * abs(w)) * t["ok"]
    out = np.zeros((int(t["day"].max()) + 1, 22))
    np.add.at(out, t["day"], x)
    return out


def sharpe(P):
    return P.mean() / P.std() * YEAR if P.std() > 0 else 0.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", default=["test1", "test2"])
    a = ap.parse_args()
    T = {f: dict(np.load(RUNS / f / "test.npz", allow_pickle=True)) for f in a.folds}
    res = {f: json.loads((RUNS / f / "result.json").read_text()) for f in a.folds}
    g = np.random.default_rng(0)
    print("| arm | trained at | charged | per-seed Sharpe (folds x seeds) | portfolio Sharpe [95%] | days' Sharpe | "
          "traded | gross bp | cost bp | IC |\n|" + "---|" * 10)
    for arm in ("wm", "fr", "sup", "simple"):
        for efq in ("0.0", "0.1", "0.5"):
            W = {f: [np.load(p).astype(np.float64) for p in sorted((RUNS / f).glob(f"w_{arm}_s*_efq{efq}.npy"))] for f in a.folds}
            if not all(W.values()):
                continue
            W = {f: [w * (abs(w) >= 1) for w in v] for f, v in W.items()}
            ics = [res[f][k]["ic"][0] for f in a.folds for k in res[f] if k.startswith(arm + "_s") and "ic" in res[f][k]]
            for c in {"0.0": (0.,), "0.1": (.1,), "0.5": (.5, 1.)}[efq]:
                each = [[sharpe(windows(w, T[f], c)) for w in W[f]] for f in a.folds]
                P = np.concatenate([(lambda x: x)(windows(np.mean(W[f], 0), T[f], c)) for f in a.folds])
                b = [sharpe(P[g.integers(len(P), size=len(P))]) for _ in range(2000)]
                d = P.sum(1)
                tot = sum(abs(np.mean(W[f], 0)[T[f]["ok"]]).sum() for f in a.folds)
                gr = sum((np.mean(W[f], 0) * T[f]["y"] * T[f]["ok"]).sum() for f in a.folds) / tot
                co = c * sum((abs(np.mean(W[f], 0)) * np.nan_to_num(T[f]["cost"]) * T[f]["ok"]).sum() for f in a.folds) / tot
                tr = np.mean([(w[T[f]["ok"]] != 0).mean() for f in a.folds for w in W[f]])
                print(f"| {arm} | {efq} | {c} | {np.mean([np.mean(e) for e in each]):.2f} "
                      f"({' / '.join(' '.join(f'{v:.1f}' for v in e) for e in each)}) | {sharpe(P):.2f} "
                      f"[{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}] | {d.mean() / d.std() * 252 ** .5:.2f} | "
                      f"{tr:.3f} | {gr:.2f} | {co:.2f} | {np.mean(ics) if ics else float('nan'):.4f} |")


if __name__ == "__main__":
    main()

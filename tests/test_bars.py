"""scripts/bars/run.py on made-up bars: no decision reads a bar of its own window or later, and the trade is what the
docstring says. CPU, no data."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "bars"))
run = pytest.importorskip("run")


@pytest.fixture
def D(monkeypatch):
    monkeypatch.setattr(run, "dev", "cpu")
    g = torch.Generator().manual_seed(0)
    d = object.__new__(run.Data)
    d.D, d.S, d.ntr = 3, 5, 2
    c = (torch.randn(3, 6, 390, generator=g) * 1e-3).cumsum(-1).exp() * 50
    B = torch.stack([c * 1.0001, c * 1.001, c * .999, c, torch.full_like(c, 1e3), torch.full_like(c, 9)], -1)
    d.spy, d.B = B[:, 0].clone(), B[:, 1:].clone()
    d.elig = torch.ones(3, 5, dtype=torch.bool)
    d.half = torch.full((3, 5), 2.)
    d.rows = d.elig.nonzero()
    d.off = torch.arange(4) * 5
    d.shift = np.array([[3, 7, 11]])
    return d


def inputs(D, d, v):
    """What the decision of day d for window v (>= V0) reads."""
    x, _ = D.views(d, 0)
    r = slice(d * 5, d * 5 + 5)
    _, cost, vol, ok = D.trades(0, 0, 3)
    return [run.norm_views(run.bucket(x[:, :v].reshape(-1, 15, 6), run.UNIFORM.expand(5 * v, 15))),
            D.simple(0, 0, 3)[r, v - run.V0], cost[r, v - run.V0], vol[r, v - run.V0], ok[r, v - run.V0]]


@pytest.mark.parametrize("v", [3, 10, 24])
def test_no_lookahead(D, v):
    before = inputs(D, 1, v)
    s = 7 + 15 * v
    D.B[1, :, s:] *= 1.7                                     # everything from the traded window's first minute on
    D.B[2] *= .5
    for a, b in zip(before, inputs(D, 1, v)):
        assert torch.equal(a, b)
    D.B[1, :, s - 1] *= 1.01                                 # and the last bar before it IS read
    assert not torch.equal(before[1], inputs(D, 1, v)[1])


def test_trade(D):
    s = 7 + 15 * 5
    D.B[1, 2, s + 1, 5] = 0                                  # no print in the second minute: in at the third's open
    y = D.trades(0, 0, 3)[0]
    x, m = D.B[1], D.spy[1]
    for i, k in ((0, 1), (2, 2)):
        want = 1e4 * (torch.log(x[i, s + 14, 3] / x[i, s + k, 0]) - torch.log(m[s + 14, 3] / m[s + k, 0]))
        assert abs(float(y[5 + i, 5 - run.V0] - want)) < .02


def test_causal_transformer(monkeypatch):
    monkeypatch.setattr(run, "dev", "cpu")
    P = run.predictor().eval()
    x, m = torch.randn(2, 75, 64), torch.zeros(2, 75, dtype=torch.bool)
    a = run.hidden(P, x, m)
    y = x.clone()
    y[:, 60:] = 9
    b = run.hidden(P, y, m)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5) and not torch.allclose(a[:, 10], b[:, 10], atol=1e-3)

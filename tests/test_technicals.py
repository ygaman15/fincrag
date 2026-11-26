import math

import numpy as np
import pandas as pd
import pytest

from finrag.tools.technicals import max_drawdown, period_returns, rsi, sma, technical_snapshot


def series(values):
    return pd.Series(values, index=pd.bdate_range("2023-01-02", periods=len(values)), dtype=float)


def test_sma():
    assert sma(series([1, 2, 3, 4]), 2).tolist()[1:] == [1.5, 2.5, 3.5]


def test_rsi_extremes_and_bounds():
    assert rsi(series(range(1, 60))).iloc[-1] == pytest.approx(100.0)
    assert rsi(series(range(60, 1, -1))).iloc[-1] == pytest.approx(0.0)
    noisy = series(100 + np.cumsum(np.random.default_rng(0).normal(0, 1, 300)))
    r = rsi(noisy).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_max_drawdown_dates():
    s = series([100, 120, 90, 95, 130, 117])
    mdd, peak, trough = max_drawdown(s)
    assert mdd == pytest.approx(-25.0)
    assert (peak, trough) == (s.index[1], s.index[2])


def test_period_returns():
    s = series(np.linspace(100, 200, 300))
    r = period_returns(s)
    assert r["1Y"] == pytest.approx((200 / s.iloc[-253] - 1) * 100)


def test_snapshot_runs_and_is_descriptive():
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, 400)))
    px = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close, "Volume": 1e6},
                      index=pd.bdate_range("2023-01-02", periods=400))
    bench = px.copy()
    snap = technical_snapshot(px, bench)
    assert snap["beta_1y_vs_nifty"] == pytest.approx(1.0)
    assert not math.isnan(snap["sma200"])
    joined = " ".join(snap["observations"]).lower()
    assert "buy" not in joined and "sell" not in joined

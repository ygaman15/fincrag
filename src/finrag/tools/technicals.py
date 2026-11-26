"""
Technical indicators and price-trend statistics (pure pandas, unit-tested).

Outputs are descriptive ("price is above its 200-day average"), never trading
signals or recommendations.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = s.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    out[(loss == 0) & gain.notna()] = 100.0
    return out


def macd(s: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    line = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    sig = line.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": sig, "hist": line - sig})


def bollinger(s: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(s, n)
    sd = s.rolling(n, min_periods=n).std()
    return pd.DataFrame({"bb_mid": mid, "bb_upper": mid + k * sd, "bb_lower": mid - k * sd})


def max_drawdown(s: pd.Series) -> tuple[float, pd.Timestamp | None, pd.Timestamp | None]:
    """Largest peak-to-trough fall, as a negative percentage, with its dates."""
    if s.empty:
        return math.nan, None, None
    running_peak = s.cummax()
    dd = s / running_peak - 1
    trough = dd.idxmin()
    peak = s.loc[:trough].idxmax()
    return float(dd.min() * 100), peak, trough


def annualized_volatility(s: pd.Series) -> float:
    r = s.pct_change().dropna()
    return float(r.std() * math.sqrt(TRADING_DAYS) * 100) if len(r) > 1 else math.nan


def beta(stock: pd.Series, bench: pd.Series) -> float:
    df = pd.concat([stock.pct_change(), bench.pct_change()], axis=1, join="inner").dropna()
    if len(df) < 30:
        return math.nan
    cov = np.cov(df.iloc[:, 0], df.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1])


def period_returns(s: pd.Series) -> dict[str, float]:
    out = {}
    for label, days in {"1M": 21, "3M": 63, "6M": 126, "1Y": 252}.items():
        out[label] = float((s.iloc[-1] / s.iloc[-1 - days] - 1) * 100) if len(s) > days else math.nan
    return out


def add_indicators(prices: pd.DataFrame) -> pd.DataFrame:
    """Price frame plus indicator columns, for charts."""
    c = prices["Close"]
    out = prices.copy()
    out["SMA50"], out["SMA200"], out["RSI14"] = sma(c, 50), sma(c, 200), rsi(c, 14)
    return pd.concat([out, macd(c), bollinger(c)], axis=1)


def technical_snapshot(prices: pd.DataFrame, bench: pd.DataFrame | None = None) -> dict:
    c = prices["Close"].dropna()
    last = float(c.iloc[-1])
    year = c.iloc[-TRADING_DAYS:]
    s50, s200, r14 = sma(c, 50).iloc[-1], sma(c, 200).iloc[-1], rsi(c).iloc[-1]
    m = macd(c).iloc[-1]
    mdd, peak, trough = max_drawdown(year)
    snap = {
        "as_of": c.index[-1].strftime("%Y-%m-%d"),
        "close": last,
        "high_52w": float(year.max()),
        "low_52w": float(year.min()),
        "pct_from_52w_high": (last / float(year.max()) - 1) * 100,
        "pct_from_52w_low": (last / float(year.min()) - 1) * 100,
        "sma50": float(s50),
        "sma200": float(s200),
        "rsi14": float(r14),
        "macd": float(m["macd"]),
        "macd_signal": float(m["signal"]),
        "returns_pct": period_returns(c),
        "volatility_1y_pct": annualized_volatility(year),
        "max_drawdown_1y_pct": mdd,
        "drawdown_peak": peak.strftime("%Y-%m-%d") if peak is not None else "",
        "drawdown_trough": trough.strftime("%Y-%m-%d") if trough is not None else "",
        "beta_1y_vs_nifty": beta(year, bench["Close"]) if bench is not None else math.nan,
    }
    snap["observations"] = describe(snap)
    return snap


def describe(s: dict) -> list[str]:
    """Plain-language, non-advisory observations."""
    obs = []
    if not math.isnan(s["sma50"]):
        side = "above" if s["close"] > s["sma50"] else "below"
        obs.append(f"Price is {side} its 50-day moving average (short-term trend reference).")
    if not math.isnan(s["sma200"]):
        side = "above" if s["close"] > s["sma200"] else "below"
        obs.append(f"Price is {side} its 200-day moving average (long-term trend reference).")
    if not (math.isnan(s["sma50"]) or math.isnan(s["sma200"])):
        state = "above" if s["sma50"] > s["sma200"] else "below"
        obs.append(
            f"The 50-day average (₹{s['sma50']:,.2f}) is {state} the 200-day average (₹{s['sma200']:,.2f}); "
            "this compares the two averages with each other, not with the price."
        )
    if not math.isnan(s["rsi14"]):
        zone = "above 70 (often called overbought)" if s["rsi14"] > 70 else (
            "below 30 (often called oversold)" if s["rsi14"] < 30 else "between 30 and 70 (neutral range)"
        )
        obs.append(f"RSI(14) is {s['rsi14']:.1f}, {zone}.")
    obs.append(f"MACD is {'above' if s['macd'] > s['macd_signal'] else 'below'} its signal line.")
    return obs


def technicals_markdown(snap: dict, company: str, ticker: str) -> str:
    f = lambda x, d=1: "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{d}f}"  # noqa: E731
    r = snap["returns_pct"]
    lines = [
        f"**{company} ({ticker}): price and technicals as of {snap['as_of']}**",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Close (₹) | {f(snap['close'], 2)} |",
        f"| 52-week range (₹) | {f(snap['low_52w'], 2)} – {f(snap['high_52w'], 2)} |",
        f"| From 52-week high (%) | {f(snap['pct_from_52w_high'])} |",
        f"| From 52-week low (%) | {f(snap['pct_from_52w_low'])} |",
        f"| Returns 1M / 3M / 6M / 1Y (%) | {f(r['1M'])} / {f(r['3M'])} / {f(r['6M'])} / {f(r['1Y'])} |",
        f"| SMA50 / SMA200 (₹) | {f(snap['sma50'], 2)} / {f(snap['sma200'], 2)} |",
        f"| RSI(14) | {f(snap['rsi14'])} |",
        f"| Volatility, 1Y annualised (%) | {f(snap['volatility_1y_pct'])} |",
        f"| Max drawdown, 1Y (%) | {f(snap['max_drawdown_1y_pct'])} |",
        f"| Beta vs Nifty 50, 1Y | {f(snap['beta_1y_vs_nifty'], 2)} |",
        "",
        *[f"- {o}" for o in snap["observations"]],
    ]
    return "\n".join(lines)

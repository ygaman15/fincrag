"""
Daily prices over plain HTTPS (httpx), replacing yfinance.

yfinance depends on curl_cffi, a compiled browser-impersonation library that
macOS security blocked on the development machine. This module makes one
ordinary request to Yahoo's public chart endpoint instead. Yahoo can rate-limit
or change this endpoint without notice; failures surface as a clear error and
the pipeline falls back to filings.
"""
from __future__ import annotations

from urllib.parse import quote

import numpy as np
import pandas as pd

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}


class PriceDataError(RuntimeError):
    pass


def parse_chart(payload: dict) -> pd.DataFrame:
    """Chart JSON -> DataFrame[Open, High, Low, Close, Volume], split/dividend adjusted."""
    chart = (payload or {}).get("chart") or {}
    if chart.get("error"):
        err = chart["error"]
        raise PriceDataError(f"{err.get('code', 'error')}: {err.get('description', err)}")
    results = chart.get("result") or []
    if not results or not results[0].get("timestamp"):
        raise PriceDataError("no price data in response")
    r = results[0]
    quote_ = r["indicators"]["quote"][0]
    offset = int(r.get("meta", {}).get("gmtoffset", 0) or 0)
    index = pd.to_datetime(np.asarray(r["timestamp"], dtype="int64") + offset, unit="s").normalize()
    df = pd.DataFrame(
        {
            "Open": quote_.get("open"),
            "High": quote_.get("high"),
            "Low": quote_.get("low"),
            "Close": quote_.get("close"),
            "Volume": quote_.get("volume"),
        },
        index=index,
        dtype=float,
    )
    adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    if adj is not None:
        factor = pd.Series(adj, index=index, dtype=float) / df["Close"]
        for col in ("Open", "High", "Low", "Close"):
            df[col] = df[col] * factor
    df = df.dropna(subset=["Close"])
    return df[~df.index.duplicated(keep="last")].sort_index()


def fetch_chart(symbol: str, range_: str = "2y", interval: str = "1d", timeout: float = 20.0) -> pd.DataFrame:
    import httpx

    url = CHART_URL.format(symbol=quote(symbol, safe=""))
    try:
        resp = httpx.get(
            url,
            params={"range": range_, "interval": interval, "includeAdjustedClose": "true"},
            headers=HEADERS,
            timeout=timeout,
            follow_redirects=True,
        )
    except httpx.HTTPError as exc:
        raise PriceDataError(f"request failed: {exc}") from exc
    if resp.status_code == 429:
        raise PriceDataError("rate-limited by Yahoo (HTTP 429); try again in a few minutes")
    if resp.status_code >= 400:
        raise PriceDataError(f"HTTP {resp.status_code} from price endpoint")
    return parse_chart(resp.json())

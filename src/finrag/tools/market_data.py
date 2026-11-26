"""
Market data: financial statements and daily prices. No yfinance.

Statements, in priority order:
  1. Screener.in export   data/financials/<TICKER>.xlsx   (export from the /consolidated/ page)
  2. CSV override          data/financials/<TICKER>/{income,balance,cashflow}.csv
     (rows = line items named as in tools/fundamentals.py, columns = period-end dates, values in ₹)

Prices: Yahoo's public chart endpoint over plain HTTPS (tools/prices.py), cached on disk.
Current price for valuation: latest close if prices load, else the price stored in the
Screener export (as of the file's date).
"""
from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path

import pandas as pd

from ..config import CACHE_DIR, FINANCIALS_DIR
from ..universe import Universe
from .prices import fetch_chart
from .screener import ScreenerData, read_data_sheet

log = logging.getLogger(__name__)
BENCHMARK = "^NSEI"  # Nifty 50


class MarketData:
    def __init__(
        self,
        universe: Universe,
        cache_dir: Path = CACHE_DIR,
        financials_dir: Path = FINANCIALS_DIR,
        ttl_hours: float = 12,
        fetch=fetch_chart,
    ):
        self.universe = universe
        self.cache_dir = cache_dir
        self.financials_dir = financials_dir
        self.ttl = ttl_hours * 3600
        self._fetch = fetch
        self._screener: dict[str, ScreenerData | None] = {}
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ helpers
    def _company(self, ticker: str):
        company = self.universe.get(ticker)
        if company is None:
            raise KeyError(f"{ticker} is not in universe.yaml")
        return company

    def _cached(self, key: str, loader):
        path = self.cache_dir / f"{key.replace('^', '_').replace('/', '_')}.pkl"
        if path.exists() and time.time() - path.stat().st_mtime < self.ttl:
            with open(path, "rb") as f:
                return pickle.load(f)
        value = loader()
        with open(path, "wb") as f:
            pickle.dump(value, f)
        return value

    # ------------------------------------------------------------------ statements
    def screener(self, ticker: str) -> ScreenerData | None:
        """The ticker's Screener export, validated against universe.yaml, or None."""
        if ticker in self._screener:
            return self._screener[ticker]
        path = self.financials_dir / f"{ticker}.xlsx"
        data = None
        if path.exists():
            data = read_data_sheet(path)
            company = self._company(ticker)
            found = self.universe.find_in_text(data.company_name) or [self.universe.resolve(data.company_name)]
            if data.company_name and ticker not in found:
                raise ValueError(
                    f"{path.name} contains '{data.company_name}', not {company.name}. "
                    f"Rename the file to the right ticker or re-export it."
                )
        self._screener[ticker] = data
        return data

    def statements(self, ticker: str) -> dict[str, pd.DataFrame]:
        data = self.screener(ticker)
        if data is not None:
            return data.statements()
        folder = self.financials_dir / ticker
        out = {}
        for kind in ("income", "balance", "cashflow"):
            f = folder / f"{kind}.csv"
            if f.exists():
                df = pd.read_csv(f, index_col=0)
                df.columns = pd.to_datetime(df.columns)
                out[kind] = df
        if out:
            return out
        raise FileNotFoundError(
            f"No financial data for {ticker}. Export it from "
            f"https://www.screener.in/company/{ticker}/consolidated/ and save it as data/financials/{ticker}.xlsx"
        )

    def statements_source(self, ticker: str) -> str:
        data = self.screener(ticker)
        if data is not None:
            return f"Screener.in consolidated export ({data.source_file}, file dated {data.file_date})"
        return f"CSV statements in data/financials/{ticker}/"

    def quarters(self, ticker: str) -> pd.DataFrame:
        data = self.screener(ticker)
        return data.quarters if data is not None else pd.DataFrame()

    # ------------------------------------------------------------------ prices
    def prices(self, ticker: str, period: str = "2y") -> pd.DataFrame:
        symbol = self._company(ticker).yf_symbol
        return self._cached(f"px_{symbol}_{period}", lambda: self._fetch(symbol, period))

    def benchmark(self, period: str = "2y") -> pd.DataFrame:
        return self._cached(f"px_{BENCHMARK}_{period}", lambda: self._fetch(BENCHMARK, period))

    def price_info(self, ticker: str) -> tuple[float | None, str]:
        """(price, note) for valuation: latest close if available, else the Screener export price."""
        try:
            px = self.prices(ticker, "2y")
            return float(px["Close"].iloc[-1]), f"close on {px.index[-1]:%d %b %Y}"
        except Exception as exc:
            log.info("live price unavailable for %s (%s); trying Screener export", ticker, exc)
        data = self.screener(ticker)
        if data is not None and data.current_price:
            return data.current_price, f"price in Screener export dated {data.file_date}"
        return None, ""

"""
Tools the pipeline can call. Each returns a ToolResult that is cited like a
document ([T1]) and never raises: a failed tool becomes an error the pipeline
can route around (fall back to filings).
"""
from __future__ import annotations

import logging
import math
from typing import Protocol

from ..schemas import ToolResult
from ..universe import Universe
from .fundamentals import build_line_items, compute_ratios, compute_valuation, fundamentals_markdown
from .market_data import MarketData
from .screener import quarterly_markdown, quarterly_table
from .technicals import technical_snapshot, technicals_markdown

log = logging.getLogger(__name__)


def jsonable(obj):
    """NaN/inf -> None and numpy scalars -> Python, so results serialise as strict JSON."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


class Tools(Protocol):
    def fundamentals(self, ticker: str) -> ToolResult: ...

    def technicals(self, ticker: str) -> ToolResult: ...


class ToolService:
    def __init__(self, universe: Universe, market: MarketData):
        self.universe = universe
        self.market = market

    def fundamentals(self, ticker: str) -> ToolResult:
        company = self.universe.get(ticker)
        name = company.name if company else ticker
        try:
            items = build_line_items(self.market.statements(ticker))
            ratios = compute_ratios(items)
            price, price_note = self.market.price_info(ticker)
            valuation = compute_valuation(items, price)
            financial = bool(company and company.financial)
            md = fundamentals_markdown(ratios, valuation, name, ticker, financial, price_note=price_note)
            quarterly = quarterly_table(self.market.quarters(ticker))
            if not quarterly.empty:
                md += "\n\n" + quarterly_markdown(quarterly)
            return ToolResult(
                tool="fundamentals",
                ticker=ticker,
                title=f"{name}: computed financial ratios",
                content=md,
                source=f"Computed by FinCRAG from {self.market.statements_source(ticker)}",
                data=jsonable(
                    {
                        "ratios": ratios.round(4).reset_index().to_dict(orient="records"),
                        "valuation": valuation,
                        "price_note": price_note,
                        "quarterly": quarterly.round(2).reset_index(names="quarter").to_dict(orient="records"),
                    }
                ),
                error=None if not ratios.empty else "no statement data",
            )
        except Exception as exc:
            log.warning("fundamentals failed for %s: %s", ticker, exc)
            return ToolResult("fundamentals", ticker, f"{name}: ratios", "", "", error=str(exc))

    def technicals(self, ticker: str) -> ToolResult:
        company = self.universe.get(ticker)
        name = company.name if company else ticker
        try:
            prices = self.market.prices(ticker, "2y")
            try:
                bench = self.market.benchmark("2y")
            except Exception:
                bench = None
            snap = technical_snapshot(prices, bench)
            return ToolResult(
                tool="technicals",
                ticker=ticker,
                title=f"{name}: price trend and technical indicators",
                content=technicals_markdown(snap, name, ticker),
                source=f"Computed by FinCRAG from daily prices (Yahoo chart data) as of {snap['as_of']}",
                data=jsonable(snap),
            )
        except Exception as exc:
            log.warning("technicals failed for %s: %s", ticker, exc)
            return ToolResult("technicals", ticker, f"{name}: technicals", "", "", error=str(exc))

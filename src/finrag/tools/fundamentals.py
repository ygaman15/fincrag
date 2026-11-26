"""
Fundamental and valuation ratios, computed deterministically.

Design rule: the LLM never does arithmetic. Every ratio in an answer comes
from these functions and is cited as a tool result ([T1]).

All inputs are statements with line items as rows and period-end dates as
columns (yfinance layout). Missing items yield NaN, never a guess.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..ingestion.metadata import fiscal_year_of

CRORE = 1e7

LINE_ITEMS: dict[str, tuple[str, list[str]]] = {
    # key: (statement, aliases in priority order)
    "revenue": ("income", ["Total Revenue", "Operating Revenue", "Revenue"]),
    "gross_profit": ("income", ["Gross Profit"]),
    "operating_income": ("income", ["Operating Income"]),
    "ebit": ("income", ["EBIT", "Operating Income"]),
    "ebitda": ("income", ["EBITDA", "Normalized EBITDA"]),
    "net_income": ("income", ["Net Income Common Stockholders", "Net Income", "Net Income From Continuing Operation Net Minority Interest"]),
    "interest_expense": ("income", ["Interest Expense", "Interest Expense Non Operating"]),
    "eps": ("income", ["Diluted EPS", "Basic EPS"]),
    "total_assets": ("balance", ["Total Assets"]),
    "capital_employed": ("balance", ["Capital Employed"]),
    "total_equity": ("balance", ["Stockholders Equity", "Common Stock Equity", "Total Equity Gross Minority Interest"]),
    "total_debt": ("balance", ["Total Debt"]),
    "current_assets": ("balance", ["Current Assets"]),
    "current_liabilities": ("balance", ["Current Liabilities"]),
    "cash": ("balance", ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"]),
    "shares": ("balance", ["Ordinary Shares Number", "Share Issued"]),
    "operating_cash_flow": ("cashflow", ["Operating Cash Flow"]),
    "capex": ("cashflow", ["Capital Expenditure"]),
    "free_cash_flow": ("cashflow", ["Free Cash Flow"]),
}

RATIO_LABELS = {
    "revenue_cr": "Revenue (₹ cr)",
    "net_income_cr": "Net profit (₹ cr)",
    "revenue_growth_pct": "Revenue growth (%)",
    "net_income_growth_pct": "Net profit growth (%)",
    "operating_margin_pct": "Operating margin, EBIT excl. other income (%)",
    "net_margin_pct": "Net margin (%)",
    "roe_pct": "ROE (%)",
    "roa_pct": "ROA (%)",
    "roce_pct": "ROCE (%)",
    "debt_to_equity": "Debt / equity (x)",
    "current_ratio": "Current ratio (x)",
    "interest_coverage": "Interest coverage (x)",
    "free_cash_flow_cr": "Free cash flow (₹ cr)",
    "eps": "EPS (₹)",
}
# For banks/NBFCs these are not meaningful (deposits are liabilities, interest is revenue).
NOT_FOR_FINANCIALS = {"operating_margin_pct", "roce_pct", "debt_to_equity", "current_ratio", "interest_coverage", "free_cash_flow_cr"}


def _series(df: pd.DataFrame | None, aliases: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for name in aliases:
        if name in df.index:
            s = pd.to_numeric(df.loc[name], errors="coerce")
            if s.notna().any():
                return s
    return None


def build_line_items(statements: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per fiscal year (ascending), one column per standard line item."""
    cols: dict[str, pd.Series] = {}
    for key, (stmt, aliases) in LINE_ITEMS.items():
        s = _series(statements.get(stmt), aliases)
        if s is None:
            continue
        s.index = [fiscal_year_of(pd.Timestamp(d)) for d in s.index]
        s = s[~s.index.duplicated(keep="first")]
        cols[key] = s
    if not cols:
        return pd.DataFrame()
    df = pd.DataFrame(cols).sort_index()
    df.index.name = "fiscal_year"
    return df


def _div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / b
    return out.replace([np.inf, -np.inf], np.nan) if isinstance(out, pd.Series) else out


def _col(items: pd.DataFrame, key: str) -> pd.Series:
    return items[key] if key in items else pd.Series(np.nan, index=items.index)


def _avg(s: pd.Series) -> pd.Series:
    """Average of opening and closing balance; falls back to closing when opening is missing."""
    return ((s + s.shift(1)) / 2).fillna(s)


def compute_ratios(items: pd.DataFrame) -> pd.DataFrame:
    if items.empty:
        return pd.DataFrame()
    rev, ni = _col(items, "revenue"), _col(items, "net_income")
    ebit = _col(items, "ebit")
    eq, assets = _col(items, "total_equity"), _col(items, "total_assets")
    fcf = _col(items, "free_cash_flow")
    fcf = fcf.fillna(_col(items, "operating_cash_flow") + _col(items, "capex"))  # capex is negative

    r = pd.DataFrame(index=items.index)
    r["revenue_cr"] = rev / CRORE
    r["net_income_cr"] = ni / CRORE
    r["revenue_growth_pct"] = rev.pct_change(fill_method=None) * 100
    r["net_income_growth_pct"] = _div(ni - ni.shift(1), ni.shift(1).abs()) * 100
    r["operating_margin_pct"] = _div(_col(items, "operating_income"), rev) * 100
    r["net_margin_pct"] = _div(ni, rev) * 100
    r["roe_pct"] = _div(ni, _avg(eq)) * 100
    r["roa_pct"] = _div(ni, _avg(assets)) * 100
    # Capital employed: equity + debt when given (Screener), else total assets - current liabilities.
    capital_employed = _col(items, "capital_employed").fillna(assets - _col(items, "current_liabilities"))
    r["roce_pct"] = _div(ebit, capital_employed) * 100
    r["debt_to_equity"] = _div(_col(items, "total_debt"), eq)
    r["current_ratio"] = _div(_col(items, "current_assets"), _col(items, "current_liabilities"))
    r["interest_coverage"] = _div(ebit, _col(items, "interest_expense").abs())
    r["free_cash_flow_cr"] = fcf / CRORE
    r["eps"] = _col(items, "eps")
    return r


def compute_valuation(items: pd.DataFrame, price: float | None) -> dict[str, float]:
    """Valuation on the latest fiscal year's figures and the current price."""
    if items.empty or price is None:
        return {}
    last = items.iloc[-1]
    get = lambda k: float(last[k]) if k in last and pd.notna(last[k]) else math.nan  # noqa: E731
    shares, eps = get("shares"), get("eps")
    mcap = price * shares
    ev = mcap + get("total_debt") - get("cash")
    return {
        "price": price,
        "basis_fiscal_year": int(items.index[-1]),
        "market_cap_cr": mcap / CRORE,
        "pe": price / eps if eps and eps > 0 else math.nan,
        "pb": mcap / get("total_equity") if get("total_equity") > 0 else math.nan,
        "ev_ebitda": ev / get("ebitda") if get("ebitda") > 0 else math.nan,
        "earnings_yield_pct": eps / price * 100 if eps == eps else math.nan,
    }


def _fmt(x: float, key: str = "") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if key.endswith("_cr") or abs(x) >= 1000:
        return f"{x:,.0f}"
    if key.endswith("_pct"):
        return f"{x:.1f}"
    return f"{x:.2f}" if abs(x) < 10 else f"{x:.1f}"


def _mult(x: float) -> str:
    text = _fmt(x)
    return text if text == "n/a" else f"{text}x"


def fundamentals_markdown(
    ratios: pd.DataFrame,
    valuation: dict[str, float],
    company: str,
    ticker: str,
    financial: bool,
    years: int = 4,
    price_note: str = "",
) -> str:
    if ratios.empty:
        return f"No financial statement data available for {company} ({ticker})."
    view = ratios.tail(years)
    cols = [f"FY{int(y) % 100:02d}" for y in view.index]
    lines = [f"**{company} ({ticker}): key financials (consolidated, annual)**", ""]
    lines.append("| Metric | " + " | ".join(cols) + " |")
    lines.append("|---|" + "---|" * len(cols))
    for key, label in RATIO_LABELS.items():
        if financial and key in NOT_FOR_FINANCIALS:
            continue
        if key in view and view[key].notna().any():
            lines.append(f"| {label} | " + " | ".join(_fmt(v, key) for v in view[key]) + " |")
    if valuation:
        fy = valuation["basis_fiscal_year"]
        lines += [
            "",
            f"**Valuation** at ₹{valuation['price']:,.2f}{f' ({price_note})' if price_note else ''} on FY{fy % 100:02d} figures: "
            f"market cap ₹{_fmt(valuation['market_cap_cr'], '_cr')} cr, "
            f"P/E {_mult(valuation['pe'])}, P/B {_mult(valuation['pb'])}"
            + ("" if financial else f", EV/EBITDA {_mult(valuation['ev_ebitda'])}")
            + ".",
        ]
    if financial:
        lines += ["", "_Bank/financial company: margin, ROCE, D/E and FCF are omitted as not meaningful._"]
    return "\n".join(lines)

"""
Loader for Screener.in "Export to Excel" workbooks.

Only the "Data Sheet" tab is read: it holds the raw numbers (the other tabs are
formulas over it). Layout, as exported:

    COMPANY NAME | TATA CONSULTANCY SERVICES LTD
    META               -> Face Value, Current Price, Market Capitalization
    PROFIT & LOSS      -> Report Date row, then Sales ... Net profit       (annual, ₹ crore)
    Quarters           -> Report Date row, then Sales ... Operating Profit (₹ crore)
    BALANCE SHEET      -> Report Date row, then Equity Share Capital ... No. of Equity Shares
    CASH FLOW:         -> Report Date row, then cash from operating/investing/financing
    PRICE:             -> year-end share price per annual column

The workbook does not say whether figures are consolidated or standalone: export
from https://www.screener.in/company/<TICKER>/consolidated/ to get consolidated.

Screener does not publish current assets/liabilities or capex in this sheet, so
current ratio and free cash flow show "n/a" rather than an estimate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..ingestion.metadata import fiscal_quarter_of, fiscal_year_of

CRORE = 1e7
_SECTIONS = {"META": "meta", "PROFIT & LOSS": "pl", "QUARTERS": "quarters", "BALANCE SHEET": "balance", "CASH FLOW": "cashflow"}


@dataclass
class ScreenerData:
    company_name: str
    source_file: str
    file_date: str
    current_price: float | None
    market_cap_cr: float | None
    sections: dict[str, pd.DataFrame]                     # raw, ₹ crore, rows = Screener labels
    year_end_price: pd.Series = field(default_factory=pd.Series)

    def statements(self) -> dict[str, pd.DataFrame]:
        return to_statements(self.sections)

    @property
    def quarters(self) -> pd.DataFrame:
        return self.sections.get("quarters", pd.DataFrame())


def _num(v) -> float:
    if v is None or v == "":
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _present(v) -> float | None:
    return None if v is None or np.isnan(v) else float(v)


def _date(v) -> pd.Timestamp | None:
    if isinstance(v, (datetime, date)):
        return pd.Timestamp(v)
    try:
        return pd.Timestamp(str(v)) if v not in (None, "") else None
    except ValueError:
        return None


def read_data_sheet(path: str | Path) -> ScreenerData:
    from openpyxl import load_workbook

    wb = load_workbook(str(path), read_only=True, data_only=True)
    if "Data Sheet" not in wb.sheetnames:
        raise ValueError(f"{Path(path).name} has no 'Data Sheet' tab; is it a Screener.in export?")
    rows = [list(r) for r in wb["Data Sheet"].iter_rows(values_only=True)]
    wb.close()

    company, meta, price_row = "", {}, None
    raw: dict[str, dict[str, list]] = {}
    dates: dict[str, list] = {}
    current = None
    for row in rows:
        label = row[0].strip() if row and isinstance(row[0], str) else ""
        values = row[1:]
        if not label:
            current = None
            continue
        key = label.upper().rstrip(":").strip()
        if key == "COMPANY NAME":
            company = str(values[0] or "").strip()
            continue
        if key in _SECTIONS:
            current = _SECTIONS[key]
            raw.setdefault(current, {})
            continue
        if key == "PRICE":
            price_row = values
            current = None
            continue
        if current == "meta":
            meta[label] = _num(values[0] if values else None)
        elif current:
            if label == "Report Date":
                dates[current] = [_date(v) for v in values]
            elif label not in raw[current]:          # duplicate labels (two "Total" rows): keep the first
                raw[current][label] = [_num(v) for v in values]

    sections = {}
    for name, items in raw.items():
        if name == "meta" or name not in dates:
            continue
        cols = [(i, d) for i, d in enumerate(dates[name]) if d is not None]
        sections[name] = pd.DataFrame(
            {d: [vals[i] if i < len(vals) else np.nan for vals in items.values()] for i, d in cols},
            index=list(items.keys()),
        )
    if "pl" not in sections:
        raise ValueError(f"{Path(path).name}: no PROFIT & LOSS section found in the Data Sheet")

    year_end_price = pd.Series(dtype=float)
    if price_row is not None and "pl" in dates:
        year_end_price = pd.Series(
            {d: _num(v) for d, v in zip(dates["pl"], price_row) if d is not None}, dtype=float
        ).dropna()

    p = Path(path)
    return ScreenerData(
        company_name=company,
        source_file=p.name,
        file_date=datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d"),
        current_price=_present(meta.get("Current Price")),
        market_cap_cr=_present(meta.get("Market Capitalization")),
        sections=sections,
        year_end_price=year_end_price,
    )


def _row(df: pd.DataFrame | None, label: str, zero_if_missing: bool = False) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if label in df.index:
        s = df.loc[label].astype(float)
        return s.fillna(0.0) if zero_if_missing else s
    return pd.Series(0.0 if zero_if_missing else np.nan, index=df.columns)


def to_statements(sections: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Convert Screener sections to the statement layout tools/fundamentals.py expects (₹, not crore)."""
    pl, bs, cf = sections.get("pl"), sections.get("balance"), sections.get("cashflow")
    pbt = _row(pl, "Profit before tax")
    interest = _row(pl, "Interest", zero_if_missing=True)
    dep = _row(pl, "Depreciation", zero_if_missing=True)
    other_inc = _row(pl, "Other Income", zero_if_missing=True)
    net = _row(pl, "Net profit")

    income = pd.DataFrame(
        {
            "Total Revenue": _row(pl, "Sales"),
            "Operating Income": pbt + interest - other_inc,        # EBIT excluding other income
            "EBIT": pbt + interest,                                # Screener's ROCE numerator
            "EBITDA": pbt + interest + dep - other_inc,            # = Screener "Operating Profit"
            "Pretax Income": pbt,
            "Tax Provision": _row(pl, "Tax"),
            "Net Income": net,
            "Interest Expense": interest,
        }
    ).T * CRORE

    statements = {"income": income}
    if bs is not None and not bs.empty:
        equity = _row(bs, "Equity Share Capital") + _row(bs, "Reserves")
        debt = _row(bs, "Borrowings", zero_if_missing=True)
        balance = pd.DataFrame(
            {
                "Total Assets": _row(bs, "Total"),
                "Stockholders Equity": equity,
                "Total Debt": debt,
                "Capital Employed": equity + debt,
                "Cash And Cash Equivalents": _row(bs, "Cash & Bank"),
            }
        ).T * CRORE
        shares = _row(bs, "No. of Equity Shares")          # a count, not crore
        balance.loc["Ordinary Shares Number"] = shares
        statements["balance"] = balance
        eps = (net * CRORE) / shares.reindex(net.index)
        statements["income"].loc["Diluted EPS"] = eps        # derived: net profit / shares outstanding
    if cf is not None and not cf.empty:
        statements["cashflow"] = pd.DataFrame({"Operating Cash Flow": _row(cf, "Cash from Operating Activity")}).T * CRORE
    return statements


def quarter_label(d: pd.Timestamp) -> str:
    return f"Q{fiscal_quarter_of(d)}FY{fiscal_year_of(d) % 100:02d}"


def quarterly_table(quarters: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Last n quarters with OPM and year-on-year growth (needs the quarter 4 periods earlier)."""
    if quarters is None or quarters.empty:
        return pd.DataFrame()
    q = quarters.T.sort_index()
    out = pd.DataFrame(index=q.index)
    out["sales_cr"] = q.get("Sales")
    out["operating_profit_cr"] = q.get("Operating Profit")
    out["opm_pct"] = out["operating_profit_cr"] / out["sales_cr"] * 100
    out["net_profit_cr"] = q.get("Net profit")
    out["sales_yoy_pct"] = out["sales_cr"].pct_change(4, fill_method=None) * 100
    out["net_profit_yoy_pct"] = (out["net_profit_cr"] - out["net_profit_cr"].shift(4)) / out["net_profit_cr"].shift(4).abs() * 100
    out = out.tail(n)
    out.index = [quarter_label(d) for d in out.index]
    return out


QUARTER_LABELS = {
    "sales_cr": "Sales (₹ cr)",
    "operating_profit_cr": "EBITDA (₹ cr)",
    "opm_pct": "EBITDA margin (%)",
    "net_profit_cr": "Net profit (₹ cr)",
    "sales_yoy_pct": "Sales growth YoY (%)",
    "net_profit_yoy_pct": "Net profit growth YoY (%)",
}


def quarterly_markdown(table: pd.DataFrame) -> str:
    if table.empty:
        return ""

    def fmt(v, key):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "n/a"
        return f"{v:,.0f}" if key.endswith("_cr") else f"{v:.1f}"

    lines = ["**Quarterly results (consolidated)**", "", "| Metric | " + " | ".join(table.index) + " |", "|---|" + "---|" * len(table.index)]
    for key, label in QUARTER_LABELS.items():
        lines.append(f"| {label} | " + " | ".join(fmt(v, key) for v in table[key]) + " |")
    return "\n".join(lines)

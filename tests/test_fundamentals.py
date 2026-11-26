import math

import pandas as pd
import pytest

from finrag.tools.fundamentals import build_line_items, compute_ratios, compute_valuation, fundamentals_markdown

DATES = pd.to_datetime(["2024-03-31", "2023-03-31", "2022-03-31"])  # yfinance order: newest first


def statements():
    income = pd.DataFrame(
        {
            DATES[0]: [1200e7, 300e7, 240e7, 260e7, 10e7, 24.0],
            DATES[1]: [1000e7, 240e7, 200e7, 210e7, 10e7, 20.0],
            DATES[2]: [900e7, 200e7, 180e7, 190e7, 10e7, 18.0],
        },
        index=["Total Revenue", "Operating Income", "Net Income", "EBIT", "Interest Expense", "Diluted EPS"],
    )
    balance = pd.DataFrame(
        {
            DATES[0]: [2000e7, 1100e7, 220e7, 800e7, 400e7, 100e7, 10e7],
            DATES[1]: [1800e7, 900e7, 200e7, 700e7, 350e7, 80e7, 10e7],
            DATES[2]: [1600e7, 800e7, 200e7, 600e7, 300e7, 60e7, 10e7],
        },
        index=["Total Assets", "Stockholders Equity", "Total Debt", "Current Assets", "Current Liabilities",
               "Cash And Cash Equivalents", "Ordinary Shares Number"],
    )
    cash = pd.DataFrame({DATES[0]: [300e7, -80e7], DATES[1]: [250e7, -60e7], DATES[2]: [220e7, -50e7]},
                        index=["Operating Cash Flow", "Capital Expenditure"])
    return {"income": income, "balance": balance, "cashflow": cash}


def test_line_items_are_keyed_by_indian_fiscal_year_ascending():
    items = build_line_items(statements())
    assert list(items.index) == [2022, 2023, 2024]
    assert items.loc[2024, "revenue"] == 1200e7


def test_ratios():
    r = compute_ratios(build_line_items(statements())).loc[2024]
    assert r["revenue_cr"] == pytest.approx(1200)
    assert r["revenue_growth_pct"] == pytest.approx(20.0)
    assert r["net_income_growth_pct"] == pytest.approx(20.0)
    assert r["operating_margin_pct"] == pytest.approx(25.0)
    assert r["net_margin_pct"] == pytest.approx(20.0)
    assert r["roe_pct"] == pytest.approx(240 / 1000 * 100)            # average equity (1100 + 900) / 2
    assert r["roce_pct"] == pytest.approx(260 / (2000 - 400) * 100)
    assert r["debt_to_equity"] == pytest.approx(220 / 1100)
    assert r["interest_coverage"] == pytest.approx(26.0)
    assert r["free_cash_flow_cr"] == pytest.approx(220)                # OCF + capex (capex negative)


def test_first_year_growth_is_nan_not_guessed():
    r = compute_ratios(build_line_items(statements())).loc[2022]
    assert math.isnan(r["revenue_growth_pct"])


def test_missing_line_items_give_nan():
    s = statements()
    s["income"] = s["income"].drop(index=["EBIT", "Operating Income"])
    r = compute_ratios(build_line_items(s)).loc[2024]
    assert math.isnan(r["roce_pct"]) and math.isnan(r["operating_margin_pct"])


def test_valuation():
    v = compute_valuation(build_line_items(statements()), price=480.0)
    assert v["pe"] == pytest.approx(20.0)
    assert v["market_cap_cr"] == pytest.approx(4800)
    assert v["pb"] == pytest.approx(4800 / 1100)
    assert math.isnan(v["ev_ebitda"])                                   # no EBITDA line item -> no guess


def test_bank_hides_irrelevant_ratios():
    items = build_line_items(statements())
    md_bank = fundamentals_markdown(compute_ratios(items), {}, "Bank", "BANK", financial=True)
    md_corp = fundamentals_markdown(compute_ratios(items), {}, "Corp", "CORP", financial=False)
    assert "| ROCE (%)" not in md_bank and "| ROCE (%)" in md_corp
    assert "| Metric | FY22 | FY23 | FY24 |" in md_corp


def test_missing_multiple_prints_na_without_suffix():
    items = build_line_items(statements())
    md = fundamentals_markdown(compute_ratios(items), compute_valuation(items, 480.0), "Corp", "CORP", financial=False)
    assert "P/E 20.0x" in md and "EV/EBITDA n/a." in md and "n/ax" not in md

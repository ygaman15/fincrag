"""Screener.in loader, tested on a workbook built with the exact Data Sheet layout of a real export."""
import math
from datetime import datetime

import pandas as pd
import pytest

openpyxl = pytest.importorskip("openpyxl")

from finrag.tools.fundamentals import build_line_items, compute_ratios, compute_valuation  # noqa: E402
from finrag.tools.market_data import MarketData  # noqa: E402
from finrag.tools.screener import quarterly_table, read_data_sheet  # noqa: E402
from finrag.universe import Company, Universe  # noqa: E402

Y = [datetime(2024, 3, 31), datetime(2025, 3, 31), datetime(2026, 3, 31)]
Q = [datetime(2025, 6, 30), datetime(2025, 9, 30), datetime(2025, 12, 31), datetime(2026, 3, 31), datetime(2026, 6, 30)]


def write_export(path, company="TATA CONSULTANCY SERVICES LTD"):
    wb = openpyxl.Workbook()
    wb.active.title = "Profit & Loss"
    ws = wb.create_sheet("Data Sheet")
    rows = [
        ["COMPANY NAME", company],
        ["LATEST VERSION", 2.1, None, None, "PLEASE DO NOT MAKE ANY CHANGES TO THIS SHEET"],
        [],
        ["META"],
        ["Number of shares"],
        ["Face Value", 1],
        ["Current Price", 500],
        ["Market Capitalization", 5000],
        [],
        ["PROFIT & LOSS"],
        ["Report Date", *Y],
        ["Sales", 1000, 1100, 1210],
        ["Power and Fuel"],                                  # label with no values
        ["Other Income", 20, 30, 40],
        ["Depreciation", 50, 55, 60],
        ["Interest", 10, 10, 10],
        ["Profit before tax", 260, 280, 300],
        ["Tax", 60, 70, 75],
        ["Net profit", 200, 210, 225],
        [],
        ["Quarters"],
        ["Report Date", *Q],
        ["Sales", 300, 310, 320, 330, 345],
        ["Operating Profit", 75, 80, 80, 85, 86],
        ["Net profit", 55, 57, 58, 60, 66],
        [],
        ["BALANCE SHEET"],
        ["Report Date", *Y],
        ["Equity Share Capital", 10, 10, 10],
        ["Reserves", 790, 890, 990],
        ["Borrowings", 100, 100, 100],
        ["Total", 1500, 1600, 1700],
        ["Net Block", 300, 300, 300],
        ["Total", 1500, 1600, 1700],                          # second "Total" (assets side)
        ["Cash & Bank", 50, 60, 70],
        ["No. of Equity Shares", 100_000_000, 100_000_000, 100_000_000],
        [],
        ["CASH FLOW:"],
        ["Report Date", *Y],
        ["Cash from Operating Activity", 240, 250, 270],
        [],
        ["PRICE:", 400, 450, 480],
    ]
    for r in rows:
        ws.append(r)
    wb.save(path)


@pytest.fixture
def export(tmp_path):
    write_export(tmp_path / "TCS.xlsx")
    return tmp_path


def test_reads_sections_meta_and_prices(export):
    d = read_data_sheet(export / "TCS.xlsx")
    assert d.company_name.startswith("TATA CONSULTANCY")
    assert (d.current_price, d.market_cap_cr) == (500, 5000)
    assert set(d.sections) == {"pl", "quarters", "balance", "cashflow"}
    assert d.year_end_price.iloc[-1] == 480


def test_ratios_from_export(export):
    items = build_line_items(read_data_sheet(export / "TCS.xlsx").statements())
    assert list(items.index) == [2024, 2025, 2026]
    r = compute_ratios(items).loc[2026]
    assert r["revenue_cr"] == pytest.approx(1210)
    assert r["operating_margin_pct"] == pytest.approx((300 + 10 - 40) / 1210 * 100)
    assert r["roe_pct"] == pytest.approx(225 / ((1000 + 900) / 2) * 100)
    assert r["roce_pct"] == pytest.approx((300 + 10) / (1000 + 100) * 100)   # equity + debt
    assert r["debt_to_equity"] == pytest.approx(0.1)
    assert r["eps"] == pytest.approx(225e7 / 1e8)
    assert math.isnan(r["current_ratio"]) and math.isnan(r["free_cash_flow_cr"])  # not in export: no guess


def test_valuation_matches_screener_market_cap(export):
    items = build_line_items(read_data_sheet(export / "TCS.xlsx").statements())
    v = compute_valuation(items, 500)
    assert v["market_cap_cr"] == pytest.approx(5000)
    assert v["ev_ebitda"] == pytest.approx((5000 + 100 - 70) / (300 + 10 + 60 - 40))


def test_quarterly_labels_and_yoy(export):
    q = quarterly_table(read_data_sheet(export / "TCS.xlsx").quarters)
    assert list(q.index)[-1] == "Q1FY27"
    assert q.loc["Q1FY27", "sales_yoy_pct"] == pytest.approx((345 / 300 - 1) * 100)
    assert math.isnan(q.loc["Q4FY26", "sales_yoy_pct"])


U = Universe([Company("TCS", "TCS.NS", "Tata Consultancy Services", aliases=("TCS", "Tata Consultancy Services")),
              Company("INFY", "INFY.NS", "Infosys", aliases=("Infosys",))])


def offline(symbol, period):
    raise RuntimeError("offline")


def test_market_data_prefers_screener_and_falls_back_to_export_price(export, tmp_path):
    m = MarketData(U, cache_dir=tmp_path / "cache", financials_dir=export, fetch=offline)
    assert "income" in m.statements("TCS")
    price, note = m.price_info("TCS")
    assert price == 500 and "Screener export" in note


def test_mislabelled_file_is_rejected(tmp_path):
    write_export(tmp_path / "INFY.xlsx", company="TATA CONSULTANCY SERVICES LTD")
    m = MarketData(U, cache_dir=tmp_path / "cache", financials_dir=tmp_path, fetch=offline)
    with pytest.raises(ValueError, match="not Infosys"):
        m.statements("INFY")


def test_missing_file_explains_how_to_export(tmp_path):
    m = MarketData(U, cache_dir=tmp_path / "cache", financials_dir=tmp_path, fetch=offline)
    with pytest.raises(FileNotFoundError, match="screener.in/company/INFY/consolidated"):
        m.statements("INFY")


def test_live_price_used_when_available(export, tmp_path):
    px = pd.DataFrame({"Close": [510.0, 512.5]}, index=pd.to_datetime(["2026-11-24", "2026-11-25"]))
    m = MarketData(U, cache_dir=tmp_path / "cache", financials_dir=export, fetch=lambda s, p: px)
    assert m.price_info("TCS") == (512.5, "close on 25 Nov 2026")

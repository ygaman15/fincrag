from datetime import date

import pytest

from finrag.ingestion.metadata import detect_section, fiscal_quarter_of, fiscal_year_of, parse_filename, scope_of


@pytest.mark.parametrize(
    "d, fy, q",
    [(date(2024, 3, 31), 2024, 4), (date(2024, 4, 1), 2025, 1), (date(2024, 12, 15), 2025, 3), (date(2025, 1, 10), 2025, 4)],
)
def test_indian_fiscal_calendar(d, fy, q):
    assert fiscal_year_of(d) == fy
    assert fiscal_quarter_of(d) == q


def test_parse_annual_and_quarterly():
    m = parse_filename("TCS_AR_FY2024.pdf")
    assert (m.ticker, m.doc_type, m.fiscal_year, m.fiscal_quarter, m.period_label) == ("TCS", "annual_report", 2024, 0, "FY24")
    m = parse_filename("INFY_CC_Q3FY25.pdf")
    assert (m.doc_type, m.fiscal_year, m.fiscal_quarter, m.period_label) == ("concall", 2025, 3, "Q3FY25")


def test_parse_announcement_uses_filing_date():
    m = parse_filename("LT_ANN_2025-02-03_order-win.pdf")
    assert m.doc_type == "announcement" and m.filing_date == "2025-02-03"
    assert (m.fiscal_year, m.fiscal_quarter) == (2025, 4)


def test_ticker_with_ampersand():
    assert parse_filename("M&M_QR_Q1FY2025.pdf").ticker == "M&M"


@pytest.mark.parametrize("bad", ["tcs_ar_fy2024.pdf", "TCS_XX_FY2024.pdf", "TCS_AR_2024.pdf", "TCS-AR-FY2024.pdf"])
def test_bad_names_rejected(bad):
    with pytest.raises(ValueError):
        parse_filename(bad)


def test_section_and_scope_tracking():
    s = detect_section("CONSOLIDATED BALANCE SHEET\nas at 31 March 2024", "")
    assert s == "Consolidated Financial Statements" and scope_of(s) == "consolidated"
    # notes pages stay inside the statements they belong to
    assert detect_section("Notes forming part of the financial statements", s) == s
    assert detect_section("plain continuation page", s) == s
    assert scope_of(detect_section("Standalone Statement of Profit and Loss", s)) == "standalone"

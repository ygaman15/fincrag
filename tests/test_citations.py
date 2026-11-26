import pytest
from langchain_core.documents import Document

from finrag.graph.citations import build_context, extract_cited_ids, is_refusal, normalize_citations, verify_numbers
from finrag.schemas import ToolResult


def test_extract_cited_ids():
    text = "Revenue rose [1]. Margins fell [2, T1] and [3][2]. Not a cite: [a]."
    assert extract_cited_ids(text) == ["1", "2", "T1", "3"]


def test_verify_numbers_accepts_rounding_and_indian_grouping():
    evidence = ["Revenue from operations 2,40,893 crore; operating margin 24.27%; P/E 18.46x"]
    answer = "Revenue was ₹2,40,893 crore [1] with a 24.3% margin [1] and P/E of 18.5x [T1]."
    assert verify_numbers(answer, evidence) == []


def test_verify_numbers_flags_invented_figures():
    evidence = ["Net profit was 45,908 crore in FY2024."]
    answer = "Net profit was ₹46,500 crore in FY2024 [1], up 9.1% [1]."
    assert verify_numbers(answer, evidence) == ["46,500", "9.1"]


def test_verify_numbers_ignores_years_small_counts_and_citations():
    assert verify_numbers("In FY2024 and 2023 the 3 segments grew [12].", ["nothing"]) == []


def test_build_context_numbers_tools_and_docs():
    tool = ToolResult("fundamentals", "TCS", "TCS: ratios", "| ROE | 50.1 |", "computed", id="T1")
    doc = Document(page_content="[TCS | AR FY24 | p.4]\ntext", metadata={
        "company": "TCS", "doc_name": "TCS_AR_FY2024.pdf", "page": 4, "section": "Consolidated Financial Statements",
        "scope": "consolidated", "ticker": "TCS"})
    ctx, cmap = build_context([doc], [tool])
    assert ctx.index("[T1]") < ctx.index("[1]")
    assert "consolidated statements" in ctx
    assert cmap["1"].page == 4 and cmap["T1"].source_type == "tool"


def test_refusal_detection():
    assert is_refusal("I couldn't find that. The context does not contain it; I cannot determine the figure.")
    assert is_refusal("This is not available in the provided documents.")
    assert not is_refusal("Revenue grew 12% [1].")


def test_lenticular_citations_from_gpt_oss_are_normalised():
    # exact style seen from gpt-oss on the first real run
    raw = "IP risks could cause losses 【1】. Macro volatility 【2】 and FX risk 【3†L4-L9】; tools 【T1, 2】."
    fixed = normalize_citations(raw)
    assert fixed == "IP risks could cause losses [1]. Macro volatility [2] and FX risk [3]; tools [T1, 2]."
    assert extract_cited_ids(fixed) == ["1", "2", "3", "T1"]
    assert normalize_citations("plain [1] stays") == "plain [1] stays"


def test_page_numbers_from_source_headers_are_not_flagged():
    # exact case from the first real run: the answer named the pages it drew from
    evidence = ["[1] SOURCE (filing: TCS — TCS_AR_FY2025.pdf, p.93 (Risk Management))\n[TCS | p.93]\nIP risks..."]
    answer = "Note: the risks above are drawn from TCS's FY25 annual report (page 93) [1]."
    assert verify_numbers(answer, evidence) == []
    assert verify_numbers("See page 94 [1].", evidence) == ["94"]


@pytest.mark.parametrize(
    "answer",
    ["risks across its FY 2025-26 annual reports [1].", "In FY25 and FY 26 [1].", "Q2 FY27 and Q1FY2027 [1].",
     "the 2024-25 and 2025/2026 reports [1]."],
)
def test_fiscal_period_labels_are_not_treated_as_figures(answer):
    assert verify_numbers(answer, ["unrelated evidence"]) == []


def test_real_figures_next_to_periods_are_still_checked():
    assert verify_numbers("FY 2025-26 revenue was 2,67,021 crore [1].", ["Revenue 2,67,021"]) == []
    assert verify_numbers("FY 2025-26 revenue was 2,70,000 crore [1].", ["Revenue 2,67,021"]) == ["2,70,000"]


def test_citation_shows_printed_page_when_known():
    doc = Document(page_content="x", metadata={"company": "TCS", "doc_name": "TCS_AR_FY2025.pdf", "page": 93,
                                               "printed_page": 91, "section": "Management Discussion & Analysis"})
    _, cmap = build_context([doc], [])
    assert "p.91 (PDF p.93)" in cmap["1"].label and cmap["1"].page == 93

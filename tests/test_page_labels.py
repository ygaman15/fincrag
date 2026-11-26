"""Printed page numbers and section detection, on a PDF built with the TCS annual-report layout."""
import pytest

from finrag.ingestion.metadata import DocMeta, detect_section, folio_candidates, printed_page_offset


def test_folio_from_running_header_and_footer():
    assert folio_candidates("91 Management Discussion and Analysis") == {91}
    assert folio_candidates("", "Integrated Annual Report 2024-25 | 91") == {91}
    assert folio_candidates("", "Integrated Annual Report 2024-25") == set()      # "25" is a year, not a folio
    assert folio_candidates("2024-25 highlights") == set()


def test_offset_by_majority_vote_survives_noise():
    pages = [(1, set()), (2, set())] + [(p, {p - 2}) for p in range(3, 30)] + [(30, {7})]  # one misread folio
    assert printed_page_offset(pages) == 2


def test_no_offset_without_consistent_folios():
    assert printed_page_offset([(1, {5}), (2, {40}), (3, set())]) is None


def test_section_comes_from_header_not_body_sentences():
    body = "Risk of IP infringement...\nThis is reported in the consolidated financial statements of the Company."
    # the body sentence must not relabel an MD&A page (real case: TCS AR FY2025 printed p.91)
    assert detect_section(body, "Management Discussion & Analysis", header="91 Management Discussion and Analysis") == \
        "Management Discussion & Analysis"
    assert detect_section("x\ny\nz\nsee consolidated financial statements", "Directors' Report") == "Directors' Report"


def test_end_to_end_on_generated_pdf(tmp_path):
    pytest.importorskip("pdfplumber")
    canvas_mod = pytest.importorskip("reportlab.pdfgen.canvas")
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    from finrag.ingestion.chunker import build_chunks
    from finrag.ingestion.pdf_parser import parse_pdf

    path = tmp_path / "TCS_AR_FY2025.pdf"
    c = canvas_mod.Canvas(str(path), pagesize=(595, 842))
    c.drawString(200, 420, "Integrated Annual Report 2024-25")      # cover: no folio
    c.showPage()
    c.drawString(72, 700, "Contents")
    c.showPage()
    for pdf_page in range(3, 9):
        c.drawString(72, 800, f"{pdf_page - 2}    Management Discussion and Analysis")
        c.drawString(72, 700, "Risk: inadequate protection of TCS IP may lead to loss of value.")
        c.drawString(72, 680, "Figures are as per the consolidated financial statements.")
        c.drawString(230, 30, "Integrated Annual Report 2024-25")
        c.showPage()
    c.save()

    meta = DocMeta(ticker="TCS", doc_type="annual_report", doc_name=path.name, fiscal_year=2025)
    chunks = build_chunks(parse_pdf(path), meta, "Tata Consultancy Services", RecursiveCharacterTextSplitter(chunk_size=400))
    page5 = [ch for ch in chunks if ch.metadata["page"] == 5][0]
    assert page5.metadata["printed_page"] == 3
    assert page5.metadata["section"] == "Management Discussion & Analysis"
    assert page5.metadata["scope"] == "unknown"
    assert "p.3 (PDF p.5)" in page5.page_content
    cover = [ch for ch in chunks if ch.metadata["page"] == 1][0]
    assert cover.metadata["printed_page"] == 0

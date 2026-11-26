"""
Chunking with three fixes over v1:

1. Token-aware sizes measured with the *embedding model's* tokenizer, so no
   chunk is silently truncated at embedding time.
2. A contextual header on every chunk ("[TCS | Annual Report FY24 | p.45 |
   Consolidated Financial Statements]"). Both BM25 and the dense model then
   see the company and period even when the body text never names them.
3. Rich metadata (ticker, fiscal year, scope, page, content type) for
   filtering, grading and exact page citations.

Pages are chunked independently so every chunk maps to exactly one page.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

from ..config import CHUNK_OVERLAP_TOKENS, CHUNK_TOKENS, EMBEDDING_MODEL, TABLE_ROWS_PER_CHUNK
from .metadata import DocMeta, detect_section, folio_candidates, printed_page_offset, scope_of
from .pdf_parser import PageContent, table_to_markdown_chunks


def make_splitter(tokenizer_name: str = EMBEDDING_MODEL):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tok,
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=CHUNK_OVERLAP_TOKENS,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )


def page_label(pdf_page: int, printed_page: int) -> str:
    return f"p.{printed_page} (PDF p.{pdf_page})" if printed_page else f"p.{pdf_page}"


def chunk_header(meta: DocMeta, company: str, page: str, section: str) -> str:
    parts = [f"{company} ({meta.ticker})", f"{meta.doc_label} {meta.period_label}"]
    if meta.filing_date:
        parts.append(f"filed {meta.filing_date}")
    parts.append(page)
    if section:
        parts.append(section)
    return "[" + " | ".join(parts) + "]"


def build_chunks(
    pages: Iterable[PageContent],
    meta: DocMeta,
    company: str,
    splitter,
    extra_metadata: dict | None = None,
) -> list[Document]:
    pages = list(pages)
    offset = printed_page_offset([(p.page_number, folio_candidates(p.header, p.footer, p.text)) for p in pages])
    chunks: list[Document] = []
    section = ""
    for page in pages:
        printed = page.page_number - offset if offset is not None and page.page_number - offset > 0 else 0
        section = detect_section(page.text, section, page.header)
        header = chunk_header(meta, company, page_label(page.page_number, printed), section)
        base = {
            "ticker": meta.ticker,
            "company": company,
            "doc_type": meta.doc_type,
            "doc_name": meta.doc_name,
            "fiscal_year": meta.fiscal_year,
            "fiscal_quarter": meta.fiscal_quarter,
            "period_label": meta.period_label,
            "filing_date": meta.filing_date,
            "page": page.page_number,          # physical PDF page: stable key for evaluation
            "printed_page": printed,           # number printed on the page, 0 if unknown
            "section": section,
            "scope": scope_of(section),
            "event_type": "",
            "sentiment": "",
            **(extra_metadata or {}),
        }
        pieces: list[tuple[str, str]] = []
        if page.text:
            pieces += [("text", t) for t in splitter.split_text(page.text) if t.strip()]
        for table in page.tables:
            pieces += [("table", t) for t in table_to_markdown_chunks(table, TABLE_ROWS_PER_CHUNK)]
        for n, (kind, body) in enumerate(pieces):
            chunks.append(
                Document(
                    page_content=f"{header}\n{body}",
                    metadata={
                        **base,
                        "content_type": kind,
                        "chunk_id": f"{Path(meta.doc_name).stem}:p{page.page_number}:{n}",
                    },
                )
            )
    return chunks

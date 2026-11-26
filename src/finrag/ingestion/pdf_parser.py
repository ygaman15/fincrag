"""
Table-aware PDF parsing.

Naive text extraction flattens financial tables into number soup
("Revenue 2,40,893 2,25,458 ...") and then chunking splits rows from their
headers. Here tables are detected per page, removed from the running text, and
emitted separately as Markdown with the header row repeated in every chunk.

Limitation: pdfplumber finds ruled tables well and borderless ones less well.
For harder layouts, swap in docling / unstructured / camelot behind parse_pdf().
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

log = logging.getLogger(__name__)


@dataclass
class PageContent:
    page_number: int                 # physical page in the PDF file, from 1
    text: str
    tables: list[list[list[str]]] = field(default_factory=list)
    header: str = ""                 # top band of the page: running header (section title, folio)
    footer: str = ""                 # bottom band: often the printed page number


def clean_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # re-join hyphenated words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_cell(cell: object) -> str:
    return re.sub(r"\s+", " ", str(cell)).strip() if cell is not None else ""


def normalise_table(rows: list[list[object]]) -> list[list[str]]:
    """Clean cells, drop empty rows/columns, discard layout artefacts."""
    cleaned = [[_clean_cell(c) for c in row] for row in rows if row]
    cleaned = [r for r in cleaned if any(r)]
    if len(cleaned) < 2:
        return []
    width = max(len(r) for r in cleaned)
    cleaned = [r + [""] * (width - len(r)) for r in cleaned]
    keep = [j for j in range(width) if any(r[j] for r in cleaned)]
    cleaned = [[r[j] for j in keep] for r in cleaned]
    return cleaned if len(keep) >= 2 else []


def table_to_markdown_chunks(rows: list[list[str]], rows_per_chunk: int) -> list[str]:
    """Split a table into Markdown chunks, repeating the header in each one."""
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    esc = lambda s: s.replace("|", "/")  # noqa: E731
    head_md = "| " + " | ".join(esc(h) or " " for h in header) + " |\n"
    head_md += "|" + "---|" * len(header) + "\n"
    chunks = []
    for i in range(0, max(len(body), 1), rows_per_chunk):
        part = body[i : i + rows_per_chunk]
        lines = ["| " + " | ".join(esc(c) for c in r) + " |" for r in part]
        chunks.append(head_md + "\n".join(lines))
    return chunks


def _outside(bboxes: list[tuple[float, float, float, float]]):
    def keep(obj: dict) -> bool:
        if "x0" not in obj or "top" not in obj:
            return True
        h_mid = (obj["x0"] + obj["x1"]) / 2
        v_mid = (obj["top"] + obj["bottom"]) / 2
        return not any(x0 <= h_mid < x1 and top <= v_mid < bottom for x0, top, x1, bottom in bboxes)

    return keep


HEADER_BAND = 0.08   # top 8% of the page
FOOTER_BAND = 0.07   # bottom 7%


def _band(page, top_frac: float, bottom_frac: float) -> str:
    """Text inside a horizontal band, read before table filtering (headers can sit inside table boxes)."""
    try:
        h = float(page.height)
        return clean_text(page.crop((0, h * top_frac, float(page.width), h * bottom_frac)).extract_text() or "")
    except Exception:
        return ""


def parse_pdf(path: str | Path) -> Iterator[PageContent]:
    import pdfplumber

    empty_pages = 0
    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            try:
                found = page.find_tables()
                bboxes = [t.bbox for t in found]
                tables = [t for t in (normalise_table(t.extract()) for t in found) if t]
                text_src = page.filter(_outside(bboxes)) if bboxes else page
                text = clean_text(text_src.extract_text() or "")
            except Exception as exc:  # a single broken page must not kill ingestion
                log.warning("page %s of %s failed: %s", i, Path(path).name, exc)
                text, tables = "", []
            if not text and not tables:
                empty_pages += 1
            yield PageContent(
                page_number=i,
                text=text,
                tables=tables,
                header=_band(page, 0.0, HEADER_BAND),
                footer=_band(page, 1.0 - FOOTER_BAND, 1.0),
            )
    if empty_pages:
        log.warning(
            "%s: %d pages had no extractable text (scanned? OCR is out of scope)",
            Path(path).name,
            empty_pages,
        )

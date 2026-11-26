"""
Document metadata: the foundation of every period/company check downstream.

File naming convention (enforced, so metadata is never guessed):

    {TICKER}_{TYPE}_{PERIOD}[_{slug}].pdf

    TYPE   AR   annual report            PERIOD  FY2024
           QR   quarterly results                Q3FY2025
           CC   earnings-call transcript         Q3FY2025
           IP   investor presentation            Q3FY2025 or FY2024
           ANN  corporate announcement           2025-01-10  (filing date)

Examples: TCS_AR_FY2024.pdf, INFY_CC_Q3FY2025.pdf, LT_ANN_2025-02-03_order-win.pdf
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

DOC_TYPES = {
    "AR": "annual_report",
    "QR": "quarterly_results",
    "CC": "concall",
    "IP": "investor_presentation",
    "ANN": "announcement",
}
DOC_LABELS = {
    "annual_report": "Annual Report",
    "quarterly_results": "Quarterly Results",
    "concall": "Earnings Call Transcript",
    "investor_presentation": "Investor Presentation",
    "announcement": "Corporate Announcement",
}

_FILENAME_RE = re.compile(
    r"^(?P<ticker>[A-Z0-9&\-]+)_(?P<type>AR|QR|CC|IP|ANN)_(?P<period>[^_]+?)(?:_(?P<slug>.+))?$"
)
_FY_RE = re.compile(r"^FY(?P<y>\d{2}|\d{4})$", re.IGNORECASE)
_QFY_RE = re.compile(r"^Q(?P<q>[1-4])FY(?P<y>\d{2}|\d{4})$", re.IGNORECASE)


@dataclass(frozen=True)
class DocMeta:
    ticker: str
    doc_type: str
    doc_name: str
    fiscal_year: int
    fiscal_quarter: int = 0          # 0 = full year / not applicable
    filing_date: str = ""            # ISO date for announcements

    @property
    def period_label(self) -> str:
        if self.fiscal_quarter:
            return f"Q{self.fiscal_quarter}FY{self.fiscal_year % 100:02d}"
        return f"FY{self.fiscal_year % 100:02d}"

    @property
    def doc_label(self) -> str:
        return DOC_LABELS.get(self.doc_type, self.doc_type)


def _year(y: str) -> int:
    return int(y) + 2000 if len(y) == 2 else int(y)


def fiscal_year_of(d: date | datetime) -> int:
    """Indian FY runs April-March and is named by its ending year (Apr 2023-Mar 2024 = FY2024)."""
    return d.year + 1 if d.month >= 4 else d.year


def fiscal_quarter_of(d: date | datetime) -> int:
    """Q1 Apr-Jun, Q2 Jul-Sep, Q3 Oct-Dec, Q4 Jan-Mar."""
    return ((d.month - 4) % 12) // 3 + 1


def parse_period(period: str) -> tuple[int, int]:
    """'FY2024' -> (2024, 0); 'Q3FY25' -> (2025, 3)."""
    if m := _FY_RE.match(period):
        return _year(m["y"]), 0
    if m := _QFY_RE.match(period):
        return _year(m["y"]), int(m["q"])
    raise ValueError(f"Unrecognised period '{period}' (expected FY2024 or Q3FY2025)")


def parse_filename(path: str | Path) -> DocMeta:
    p = Path(path)
    m = _FILENAME_RE.match(p.stem)
    if not m:
        raise ValueError(
            f"'{p.name}' does not follow {{TICKER}}_{{AR|QR|CC|IP|ANN}}_{{PERIOD}}.pdf"
        )
    doc_type = DOC_TYPES[m["type"]]
    if doc_type == "announcement":
        d = datetime.strptime(m["period"], "%Y-%m-%d").date()
        return DocMeta(
            ticker=m["ticker"],
            doc_type=doc_type,
            doc_name=p.name,
            fiscal_year=fiscal_year_of(d),
            fiscal_quarter=fiscal_quarter_of(d),
            filing_date=d.isoformat(),
        )
    fy, q = parse_period(m["period"])
    return DocMeta(ticker=m["ticker"], doc_type=doc_type, doc_name=p.name, fiscal_year=fy, fiscal_quarter=q)


# --------------------------------------------------------------------------
# Section + statement-scope tracking for annual reports
# --------------------------------------------------------------------------
# Standalone vs consolidated numbers differ (often a lot); tagging the scope of
# each page lets the grader reject the wrong one.
_SECTION_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"consolidated (balance sheet|statement of profit|financial statements|statement of cash)", re.I), "Consolidated Financial Statements"),
    (re.compile(r"standalone (balance sheet|statement of profit|financial statements|statement of cash)", re.I), "Standalone Financial Statements"),
    (re.compile(r"independent auditor", re.I), "Auditor's Report"),
    (re.compile(r"management discussion|management's discussion", re.I), "Management Discussion & Analysis"),
    (re.compile(r"risk management|risks and concerns|principal risks", re.I), "Risk Management"),
    (re.compile(r"board'?s report|directors'? report", re.I), "Directors' Report"),
    (re.compile(r"corporate governance", re.I), "Corporate Governance"),
    (re.compile(r"business responsibility", re.I), "Business Responsibility & Sustainability"),
    (re.compile(r"chairman'?s (message|letter|statement)", re.I), "Chairman's Message"),
    (re.compile(r"notes (forming part of|to) the", re.I), "Notes to Accounts"),
]


def detect_section(page_text: str, current: str, header: str = "") -> str:
    """Section from the page's running header, else its first lines; otherwise keep the current one.

    Only short, heading-like lines are considered. v2.0 scanned the first 12 lines of body
    text, so a sentence such as "...as per the consolidated financial statements..." could
    relabel a Management Discussion page as financial statements (seen on TCS AR FY2025 p.91).
    """
    lines = [l.strip() for l in header.splitlines() if l.strip()]
    lines += [l.strip() for l in page_text.splitlines() if l.strip()][:3]
    for line in lines:
        if len(line) > 90:
            continue
        for pattern, label in _SECTION_PATTERNS:
            if pattern.search(line):
                if label == "Notes to Accounts" and "Financial Statements" in current:
                    return current  # notes belong to the statements already being read
                return label
    return current


# --------------------------------------------------------------------------
# Printed page numbers
# --------------------------------------------------------------------------
# Citations used the PDF's physical page (93), but readers look up the number printed
# on the page (91): covers and front matter shift the two. The printed number is found
# as a folio at the start or end of a header/footer line; a single offset per document
# is taken by majority vote, which is robust to pages with no or misread folios.
_FOLIO_START_RE = re.compile(r"^(\d{1,3})(?=\s|$)(?!\s*[-–/]\s*\d)")   # "91 Management Discussion..."
_FOLIO_END_RE = re.compile(r"(?<![\d\-–/.,])(\d{1,3})$")                 # "Integrated Annual Report | 91"


def folio_candidates(header: str, footer: str = "", page_text: str = "") -> set[int]:
    body = [l.strip() for l in page_text.splitlines() if l.strip()]
    lines = [l.strip() for l in (header + "\n" + footer).splitlines() if l.strip()] + body[:2] + body[-2:]
    found = set()
    for line in lines:
        if len(line) > 90:
            continue
        for rx in (_FOLIO_START_RE, _FOLIO_END_RE):
            m = rx.search(line)
            if m and int(m.group(1)) > 0:
                found.add(int(m.group(1)))
    return found


def printed_page_offset(pages: list[tuple[int, set[int]]], min_share: float = 0.3) -> int | None:
    """pdf_page - printed_page for the document, or None if no consistent folio pattern."""
    votes: Counter = Counter()
    for pdf_page, candidates in pages:
        for n in candidates:
            votes[pdf_page - n] += 1
    if not votes:
        return None
    offset, hits = votes.most_common(1)[0]
    return offset if hits >= max(3, min_share * len(pages)) else None


def scope_of(section: str) -> str:
    s = section.lower()
    if "consolidated" in s:
        return "consolidated"
    if "standalone" in s:
        return "standalone"
    return "unknown"

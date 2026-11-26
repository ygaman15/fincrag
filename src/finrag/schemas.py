"""
Typed contracts between pipeline stages.

LLM outputs are parsed into Pydantic models (structured output) instead of
string matching -- v1 used `ans.startswith("Y")`, which breaks as soon as the
model adds a word of preamble.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import re

from pydantic import BaseModel, Field, field_validator

DocType = Literal[
    "annual_report", "quarterly_results", "concall", "announcement", "investor_presentation"
]


# --------------------------------------------------------------------------
# LLM structured outputs
# --------------------------------------------------------------------------
class QueryAnalysis(BaseModel):
    """What the question is about. Produced by the small grader model."""

    companies: list[str] = Field(
        default_factory=list,
        description="Company names or tickers exactly as written in the question.",
    )
    fiscal_year: int | None = Field(
        None,
        description="Indian fiscal year as its ending year: FY24, FY2023-24 and "
        "'year ended March 2024' all become 2024. Null if not stated.",
    )
    fiscal_quarter: int | None = Field(
        None, ge=1, le=4, description="1-4 if a quarter is stated (Q3FY25 -> 3)."
    )
    period_reference: Literal["explicit", "latest", "none"] = Field(
        "none",
        description="'explicit' if a period is named, 'latest' for words like "
        "latest/recent/current/last quarter, otherwise 'none'.",
    )
    statement_scope: Literal["consolidated", "standalone", "unspecified"] = "unspecified"
    metrics: list[str] = Field(
        default_factory=list, description="Financial metrics asked about, e.g. ROE, revenue."
    )
    needs_fundamentals: bool = Field(
        False, description="True if annual ratios/financial figures must be computed."
    )
    needs_technicals: bool = Field(
        False, description="True if price trend, returns or technical indicators are asked."
    )
    needs_documents: bool = Field(
        True,
        description="True if filings are needed to explain why/how, management "
        "commentary, risks, segments, quarterly numbers or announcements.",
    )
    needs_news: bool = Field(False, description="True if recent news is asked about.")
    doc_types: list[DocType] = Field(
        default_factory=list,
        description="Document types most likely to contain the answer; empty if unsure.",
    )
    asks_for_advice: bool = Field(
        False, description="True if the user asks whether to buy, sell or hold."
    )

    # LLMs often copy "FY27" literally (returning 27) despite the instructions, or return
    # strings like "FY2026-27". Normalise in code instead of trusting the prompt.
    @field_validator("fiscal_year", mode="before")
    @classmethod
    def _normalise_fiscal_year(cls, v):
        if v is None or v == "":
            return None
        if isinstance(v, str):
            digits = re.findall(r"\d+", v)
            if not digits:
                return None
            v = digits[-1]  # "2026-27" -> "27"; "FY2027" -> "2027"
        v = int(v)
        if v < 100:
            v += 2000
        return v if 1990 <= v <= 2100 else None

    @field_validator("fiscal_quarter", mode="before")
    @classmethod
    def _normalise_quarter(cls, v):
        if isinstance(v, str):
            m = re.search(r"[1-4]", v)
            return int(m.group()) if m else None
        return v

class ResolvedQuery(QueryAnalysis):
    """QueryAnalysis plus fields filled deterministically by code, never by the LLM."""

    tickers: list[str] = Field(default_factory=list)
    period_resolved_from_catalog: bool = False


class DocGrade(BaseModel):
    """Per-document grade. Three checks instead of one yes/no."""

    relevant: bool = Field(description="Does the passage help answer the question?")
    company_match: Literal["yes", "no", "unclear"] = Field(
        description="Is the passage about the company the question asks about?"
    )
    period_match: Literal["yes", "no", "unclear", "not_applicable"] = Field(
        description="Does the passage cover the fiscal period asked about? Comparative "
        "prior-year figures inside a later report count as 'yes'. Use "
        "'not_applicable' if the question names no period."
    )
    reason: str = Field(description="One short sentence explaining the grade.")


class RefinedPassage(BaseModel):
    relevant_text: str = Field(
        description="Only the sentences or table rows needed to answer, copied verbatim. "
        "Empty string if nothing is relevant."
    )


class WebQuery(BaseModel):
    query: str = Field(description="A concise search-engine query (max 12 words).")


# --------------------------------------------------------------------------
# Pipeline outputs
# --------------------------------------------------------------------------
@dataclass
class ToolResult:
    tool: str                      # "fundamentals" | "technicals"
    ticker: str
    title: str
    content: str                   # markdown shown to the LLM and the user
    source: str                    # provenance description
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    id: str = ""                   # assigned by the pipeline: T1, T2, ...


@dataclass
class Citation:
    id: str                        # "1", "2", "T1"
    label: str                     # human-readable source line
    source_type: str               # filing | tool | web_filing | web_news
    ticker: str = ""
    doc_name: str = ""
    page: int | None = None
    url: str = ""


@dataclass
class AnswerResult:
    question: str
    answer: str
    citations: list[Citation]
    verdict: str                   # correct | ambiguous | incorrect | skipped | tools_only | no_evidence
    trace: list[str]
    tickers: list[str] = field(default_factory=list)
    fiscal_year: int | None = None
    grades: list[dict[str, Any]] = field(default_factory=list)
    unverified_numbers: list[str] = field(default_factory=list)
    invalid_citation_ids: list[str] = field(default_factory=list)
    web_used: bool = False
    filter_relaxed: bool = False
    retrieved: list[dict[str, Any]] = field(default_factory=list)   # pre-grading (for eval)
    context: str = ""                                               # what the generator saw
    tool_results: list[ToolResult] = field(default_factory=list)
    latency_s: float = 0.0
    llm_calls: int = 0
    variant: str = ""

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict

        return asdict(self)

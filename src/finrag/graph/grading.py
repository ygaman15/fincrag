"""
Grading logic (pure functions, unit-tested).

The CRAG paper (Yan et al., 2024) grades retrieval into three actions:
  correct   -> at least one document is clearly right  -> refine and answer
  incorrect -> every document is wrong                 -> discard, search the web
  ambiguous -> otherwise                               -> refine AND search the web

v1 used a binary YES/NO and only fell back when *zero* documents passed.
Here each document gets three checks (relevance, company, period), because the
typical financial-RAG failure is a passage that is on-topic but about the
wrong company, the wrong year, or the standalone instead of consolidated entity.
"""
from __future__ import annotations

from typing import Iterable, Literal

from ..schemas import DocGrade

Label = Literal["correct", "ambiguous", "incorrect"]


def label_three_way(g: DocGrade) -> Label:
    if not g.relevant or g.company_match == "no" or g.period_match == "no":
        return "incorrect"
    if g.company_match == "yes" and g.period_match in ("yes", "not_applicable"):
        return "correct"
    return "ambiguous"


def label_binary(g: DocGrade) -> Label:
    return "correct" if g.relevant else "incorrect"


def aggregate(labels: Iterable[Label]) -> Label:
    labels = list(labels)
    if any(l == "correct" for l in labels):
        return "correct"
    if labels and all(l == "incorrect" for l in labels):
        return "incorrect"
    return "ambiguous" if labels else "incorrect"


def ticker_mismatch(meta: dict, tickers: list[str]) -> bool:
    """Cheap deterministic pre-check: a filing about another company is never correct.

    Only filings carry a ticker; web results are left to the LLM grader.
    Period is *not* pre-checked here: a FY2025 annual report legitimately
    contains FY2024 comparatives, so that judgement needs the LLM.
    """
    t = meta.get("ticker")
    return bool(tickers) and bool(t) and t not in tickers


FALLBACK_GRADE = DocGrade(
    relevant=True,
    company_match="unclear",
    period_match="unclear",
    reason="grader failed; treated as ambiguous",
)

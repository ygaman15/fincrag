"""
All LLM calls behind one small interface.

Why a wrapper:
* structured outputs (Pydantic) instead of string parsing;
* grading and refinement run as parallel batches (v1 graded documents one
  after another);
* every call degrades gracefully: a failed analysis falls back to defaults, a
  failed grade becomes 'ambiguous', so one bad response never crashes the graph;
* the pipeline can be tested end to end with a fake that implements the same
  methods (see tests/test_pipeline.py).
"""
from __future__ import annotations

import logging
from datetime import date
from typing import Protocol

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser

from ..config import GENERATOR_MODEL, GRADER_MODEL
from ..schemas import DocGrade, QueryAnalysis, RefinedPassage, WebQuery
from . import prompts
from .grading import FALLBACK_GRADE

log = logging.getLogger(__name__)
MAX_CONCURRENCY = 6
PASSAGE_CHARS = 4000


class LLM(Protocol):
    calls: int

    def analyze(self, question: str) -> QueryAnalysis: ...

    def grade(self, question: str, docs: list[Document], companies: str, period: str, scope: str) -> list[DocGrade]: ...

    def refine(self, question: str, docs: list[Document]) -> list[str]: ...

    def rewrite_for_web(self, question: str, companies: str, period: str) -> str: ...

    def generate(self, question: str, context: str) -> str: ...


def _today() -> str:
    return date.today().strftime("%d %B %Y")


class FinLLM:
    def __init__(self, grader=None, generator=None):
        if grader is None or generator is None:
            from langchain_groq import ChatGroq

            grader = grader or ChatGroq(model=GRADER_MODEL, temperature=0, max_retries=6)
            generator = generator or ChatGroq(model=GENERATOR_MODEL, temperature=0, max_retries=6)
        self.grader = grader
        self.generator = generator
        self.calls = 0
        # strict=True (evaluation): any failed call raises instead of falling back, so a
        # rate-limited, degraded run is never recorded as a normal result.
        self.strict = False

        self._analyze = prompts.ANALYZE | grader.with_structured_output(QueryAnalysis)
        self._grade = prompts.GRADE | grader.with_structured_output(DocGrade)
        self._refine = prompts.REFINE | grader.with_structured_output(RefinedPassage)
        self._rewrite = prompts.REWRITE | grader.with_structured_output(WebQuery)
        self._generate = prompts.GENERATE | generator | StrOutputParser()

    def _raise_if_strict(self, results: list) -> None:
        if self.strict:
            for r in results:
                if isinstance(r, Exception):
                    raise r

    def analyze(self, question: str) -> QueryAnalysis:
        self.calls += 1
        try:
            return self._analyze.invoke({"question": question, "today": _today()})
        except Exception as exc:
            if self.strict:
                raise
            log.warning("query analysis failed, using defaults: %s", exc)
            return QueryAnalysis()

    def grade(self, question, docs, companies, period, scope) -> list[DocGrade]:
        if not docs:
            return []
        self.calls += len(docs)
        inputs = [
            {
                "question": question,
                "passage": d.page_content[:PASSAGE_CHARS],
                "companies": companies,
                "period": period,
                "scope": scope,
            }
            for d in docs
        ]
        out = self._grade.batch(inputs, config={"max_concurrency": MAX_CONCURRENCY}, return_exceptions=True)
        self._raise_if_strict(out)
        return [g if isinstance(g, DocGrade) else FALLBACK_GRADE for g in out]

    def refine(self, question: str, docs: list[Document]) -> list[str]:
        if not docs:
            return []
        self.calls += len(docs)
        inputs = [{"question": question, "passage": d.page_content[:PASSAGE_CHARS]} for d in docs]
        out = self._refine.batch(inputs, config={"max_concurrency": MAX_CONCURRENCY}, return_exceptions=True)
        self._raise_if_strict(out)
        # On failure keep the original passage: losing evidence is worse than a longer context.
        return [
            r.relevant_text if isinstance(r, RefinedPassage) else d.page_content
            for r, d in zip(out, docs)
        ]

    def rewrite_for_web(self, question: str, companies: str, period: str) -> str:
        self.calls += 1
        try:
            return self._rewrite.invoke({"question": question, "companies": companies, "period": period}).query
        except Exception as exc:
            if self.strict:
                raise
            log.warning("query rewrite failed, using original question: %s", exc)
            return question

    def generate(self, question: str, context: str) -> str:
        self.calls += 1
        return self._generate.invoke({"question": question, "context": context, "today": _today()})

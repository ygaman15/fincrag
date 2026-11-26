"""
Structured stock research report.

Deterministic sections (financials, valuation, technicals) come straight from
the tools. Narrative sections are answered by the pipeline, each with its own
citations, which are then renumbered into one global source list.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from .catalog import latest_period
from .config import DISCLAIMER
from .graph.pipeline import FinRAGPipeline
from .schemas import AnswerResult, Citation, ToolResult

NARRATIVE_SECTIONS = {
    "Business overview": "Describe {name}'s business in FY{fy}: main segments, products or services, and revenue mix.",
    "What drove performance": "What were the main drivers of {name}'s revenue and profit change in FY{fy}? Explain using reported figures.",
    "Key risks": "What are the major risks and concerns for {name} disclosed by management in FY{fy}?",
    "Management outlook": "What outlook, guidance, strategy or capex plans has {name}'s management discussed recently?",
}


@dataclass
class ResearchReport:
    ticker: str
    company: str
    fiscal_year: int | None
    generated_at: str
    fundamentals: ToolResult | None = None
    technicals: ToolResult | None = None
    sections: dict[str, AnswerResult] = field(default_factory=dict)
    announcements: AnswerResult | None = None
    news: AnswerResult | None = None

    def to_markdown(self) -> str:
        sources: list[Citation] = []
        index: dict[tuple, int] = {}

        def renumber(result: AnswerResult) -> str:
            local = {c.id: c for c in result.citations}

            def sub(m: re.Match) -> str:
                ids = []
                for part in m.group(1).split(","):
                    c = local.get(part.strip())
                    if c is None:
                        continue
                    key = (c.source_type, c.doc_name, c.page, c.url, c.label if c.source_type == "tool" else "")
                    if key not in index:
                        sources.append(c)
                        index[key] = len(sources)
                    ids.append(str(index[key]))
                return "[" + ", ".join(ids) + "]" if ids else ""

            return re.sub(r"\[\s*((?:T?\d+)(?:\s*,\s*T?\d+)*)\s*\]", sub, result.answer)

        fy = f" (FY{self.fiscal_year % 100:02d})" if self.fiscal_year else ""
        out = [
            f"# {self.company} ({self.ticker}) — research report{fy}",
            f"_Generated {self.generated_at} by FinCRAG. Every statement is linked to a numbered source._",
            "",
        ]
        if self.fundamentals:
            out += ["## Financials and valuation", self.fundamentals.content, f"_Source: {self.fundamentals.source}_", ""]
        if self.technicals:
            out += ["## Price trend and technicals", self.technicals.content, f"_Source: {self.technicals.source}_", ""]
        for title, result in self.sections.items():
            out += [f"## {title}", renumber(result), ""]
            if result.unverified_numbers:
                out += [f"_Numbers not matched to sources: {', '.join(result.unverified_numbers)}_", ""]
        if self.announcements:
            out += ["## Recent corporate announcements", renumber(self.announcements), ""]
        if self.news:
            out += ["## Recent news", renumber(self.news), ""]
        out += ["## Sources"]
        for i, c in enumerate(sources, start=1):
            out.append(f"{i}. {c.label}" + (f" — {c.url}" if c.url and c.url not in c.label else ""))
        out += ["", f"> {DISCLAIMER}"]
        return "\n".join(out)


def _as_result(question: str, payload: dict) -> AnswerResult:
    return AnswerResult(
        question=question,
        answer=payload["answer"],
        citations=payload["citations"],
        verdict="report",
        trace=[],
        unverified_numbers=payload["unverified"],
    )


def generate_report(pipeline: FinRAGPipeline, ticker: str, include_news: bool = True) -> ResearchReport:
    company = pipeline.universe.get(ticker) if pipeline.universe else None
    if company is None:
        raise KeyError(f"{ticker} is not in universe.yaml")
    lp = latest_period(pipeline.catalog, ticker, ["annual_report"]) or latest_period(pipeline.catalog, ticker)
    fy = lp[0] if lp else None

    report = ResearchReport(
        ticker=ticker,
        company=company.name,
        fiscal_year=fy,
        generated_at=datetime.now().strftime("%d %b %Y %H:%M"),
    )
    if pipeline.tools:
        f, t = pipeline.tools.fundamentals(ticker), pipeline.tools.technicals(ticker)
        report.fundamentals = None if f.error else f
        report.technicals = None if t.error else t

    for title, template in NARRATIVE_SECTIONS.items():
        q = template.format(name=company.name, fy=fy or "the latest year")
        report.sections[title] = pipeline.ask(q, ticker_hint=ticker)

    recent = pipeline.retriever.latest(ticker, "announcement", n=pipeline.config.gen_k)
    if recent:
        q = f"Summarise these recent corporate announcements by {company.name}, newest first, one line each with its date and event type."
        report.announcements = _as_result(q, pipeline.compose_answer(q, recent, []))

    if include_news and pipeline.web is not None:
        from .retrieval.web import trusted_domains

        hits = pipeline.web.search(
            f"{company.name} latest news", trusted_domains([company.ir_domain or ""], include_news=True), True, 5
        )
        if hits:
            q = f"Summarise the most relevant recent news about {company.name}. Label each item as news."
            report.news = _as_result(q, pipeline.compose_answer(q, hits, []))
    return report

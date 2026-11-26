"""
FinCRAG: finance-adapted Corrective RAG as a LangGraph state machine.

    START -> analyze -> tools --(documents needed?)--> retrieve -> grade
                          |                                         |
                          +--(tool results suffice)--> generate     +-- correct   -> refine -> generate
                                                                    +-- ambiguous -> refine -> web_search -> generate
                                                                    +-- incorrect -> web_search -> generate

Every stage is switchable through PipelineConfig, which is how the evaluation
compares vanilla RAG, the original generic CRAG and this pipeline on the same
questions.
"""
from __future__ import annotations

import logging
import operator
import time
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document

from ..catalog import Catalog, describe, latest_period
from ..config import DISCLAIMER, VARIANTS, PipelineConfig
from ..retrieval.hybrid import Retriever
from ..retrieval.sparse import Filter
from ..retrieval.web import WebSearch, trusted_domains
from ..schemas import AnswerResult, Citation, ResolvedQuery, ToolResult
from ..tools.service import Tools
from ..universe import Universe
from .citations import build_context, extract_cited_ids, normalize_citations, verify_numbers
from .grading import aggregate, label_binary, label_three_way, ticker_mismatch
from .llm import LLM

log = logging.getLogger(__name__)


class FinState(TypedDict, total=False):
    question: str
    ticker_hint: str | None
    query: ResolvedQuery
    tool_results: list[ToolResult]
    retrieved: list[Document]
    documents: list[Document]
    grades: list[dict[str, Any]]
    verdict: str
    filter_relaxed: bool
    web_used: bool
    answer: str
    citations: list[Citation]
    unverified: list[str]
    invalid_ids: list[str]
    context: str
    trace: Annotated[list[str], operator.add]


def period_label(rq: ResolvedQuery) -> str:
    if rq.fiscal_year is None:
        return "not specified"
    fy = f"FY{rq.fiscal_year}"
    return f"Q{rq.fiscal_quarter}{fy}" if rq.fiscal_quarter else fy


class FinRAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLM,
        tools: Tools | None = None,
        web: WebSearch | None = None,
        universe: Universe | None = None,
        catalog: Catalog | None = None,
        config: PipelineConfig = VARIANTS["fin_crag"],
    ):
        self.retriever = retriever
        self.llm = llm
        self.tools = tools
        self.web = web
        self.universe = universe
        self.catalog = catalog or {}
        self.config = config
        self.graph = self._build_graph()

    def with_config(self, config: PipelineConfig) -> "FinRAGPipeline":
        """Same components, different variant (used by the evaluation)."""
        return FinRAGPipeline(self.retriever, self.llm, self.tools, self.web, self.universe, self.catalog, config)

    # ------------------------------------------------------------------ helpers
    @property
    def _web_on(self) -> bool:
        return self.config.web != "off" and self.web is not None

    def _company_names(self, rq: ResolvedQuery) -> str:
        if not rq.tickers:
            return "not specified (infer from the question)"
        names = []
        for t in rq.tickers:
            c = self.universe.get(t) if self.universe else None
            names.append(f"{c.name} ({t})" if c else t)
        return ", ".join(names)

    def _filter(self, rq: ResolvedQuery) -> Filter | None:
        where: Filter = {}
        if rq.tickers:
            where["ticker"] = list(rq.tickers)
        if rq.fiscal_year:
            # FY+1 reports carry FY comparatives, so they are candidates too; the grader decides.
            where["fiscal_year"] = [rq.fiscal_year, rq.fiscal_year + 1]
        if rq.doc_types:
            where["doc_type"] = list(rq.doc_types)
        return where or None

    def _wants_news(self, state: FinState) -> bool:
        return self._web_on and state["query"].needs_news

    # ------------------------------------------------------------------ nodes
    def _analyze(self, state: FinState) -> dict:
        q, cfg = state["question"], self.config
        if not cfg.use_query_analysis:
            return {"query": ResolvedQuery(), "trace": ["analyze: skipped by variant"]}

        qa = self.llm.analyze(q)
        tickers = self.universe.find_in_text(q) if self.universe else []
        for mention in qa.companies:
            t = self.universe.resolve(mention) if self.universe else None
            if t and t not in tickers:
                tickers.append(t)
        note = ""
        if not tickers and state.get("ticker_hint"):
            tickers, note = [state["ticker_hint"]], " (from selected company)"
        rq = ResolvedQuery(**qa.model_dump(), tickers=tickers[: cfg.max_tickers])

        if rq.fiscal_year is None and rq.period_reference == "latest" and rq.tickers:
            lp = latest_period(self.catalog, rq.tickers[0], rq.doc_types or None)
            if lp:
                rq.fiscal_year = lp[0]
                rq.fiscal_quarter = rq.fiscal_quarter or (lp[1] or None)
                rq.period_resolved_from_catalog = True

        routes = [n for n, on in [("fundamentals", rq.needs_fundamentals), ("technicals", rq.needs_technicals),
                                   ("documents", rq.needs_documents), ("news", rq.needs_news)] if on]
        return {
            "query": rq,
            "trace": [
                f"analyze: companies={rq.tickers or '-'}{note}; period={period_label(rq)}"
                f"{' (latest indexed)' if rq.period_resolved_from_catalog else ''}; "
                f"scope={rq.statement_scope}; needs={'+'.join(routes) or '-'}"
            ],
        }

    def _run_tools(self, state: FinState) -> dict:
        rq, cfg = state["query"], self.config
        if not (cfg.use_tools and self.tools and rq.tickers and (rq.needs_fundamentals or rq.needs_technicals)):
            return {"tool_results": []}
        results: list[ToolResult] = []
        for t in rq.tickers:
            if rq.needs_fundamentals:
                results.append(self.tools.fundamentals(t))
            if rq.needs_technicals:
                results.append(self.tools.technicals(t))
        ok = [r for r in results if not r.error]
        for i, r in enumerate(ok, start=1):
            r.id = f"T{i}"
        failed = [f"{r.tool}:{r.ticker} ({r.error})" for r in results if r.error]
        msg = f"tools: ran {', '.join(f'{r.tool}:{r.ticker}' for r in ok) or 'none'}"
        return {"tool_results": ok, "trace": [msg + (f"; failed {failed}" if failed else "")]}

    def _retrieve(self, state: FinState) -> dict:
        q, rq, cfg = state["question"], state["query"], self.config
        where = self._filter(rq) if cfg.use_metadata_filter else None
        search_q = q
        if self.universe:  # add full company names the user abbreviated ("Infy" -> "Infosys")
            companies = [self.universe.get(t) for t in rq.tickers]
            missing = [c.name for c in companies if c and c.name.lower() not in q.lower()]
            search_q = " ".join([q, *missing])
        docs = self.retriever.search(search_q, where, cfg.recall_k, cfg.rerank_pool, cfg.rerank_top_n)
        relaxed = False
        if where and len(docs) < cfg.min_filtered_hits and set(where) - {"ticker"}:
            loose = {"ticker": where["ticker"]} if "ticker" in where else None
            docs = self.retriever.search(search_q, loose, cfg.recall_k, cfg.rerank_pool, cfg.rerank_top_n)
            relaxed = True
        return {
            "retrieved": docs,
            "documents": docs,
            "filter_relaxed": relaxed,
            "trace": [f"retrieve: {len(docs)} chunks; filter={where}{' -> relaxed to company only' if relaxed else ''}"],
        }

    def _grade_docs(self, question: str, rq: ResolvedQuery, docs: list[Document]) -> list[tuple[Document, str, str]]:
        cfg = self.config
        labeler = label_three_way if cfg.grading == "three_way" else label_binary
        pre: dict[int, tuple[str, str]] = {}
        to_llm: list[tuple[int, Document]] = []
        for i, d in enumerate(docs):
            if cfg.grading == "three_way" and ticker_mismatch(d.metadata, rq.tickers):
                pre[i] = ("incorrect", "different company (metadata check, no LLM call)")
            elif cfg.rerank_skip_below and d.metadata.get("rerank_score", 1.0) < cfg.rerank_skip_below:
                pre[i] = ("incorrect", "below reranker threshold (no LLM call)")
            else:
                to_llm.append((i, d))
        scope = rq.statement_scope if rq.statement_scope != "unspecified" else "consolidated unless the question says otherwise"
        grades = self.llm.grade(question, [d for _, d in to_llm], self._company_names(rq), period_label(rq), scope)
        for (i, _), g in zip(to_llm, grades):
            pre[i] = (labeler(g), g.reason)
        return [(d, *pre[i]) for i, d in enumerate(docs)]

    def _grade(self, state: FinState) -> dict:
        cfg = self.config
        if cfg.grading == "none":
            return {"verdict": "skipped", "grades": [], "trace": ["grade: skipped by variant"]}
        graded = self._grade_docs(state["question"], state["query"], state["documents"])
        verdict = aggregate(label for _, label, _ in graded)
        wanted = {"correct"} if verdict == "correct" else {"ambiguous"}
        keep = [d for d, label, _ in graded if label in wanted]
        info = [
            {
                "chunk_id": d.metadata.get("chunk_id"),
                "label": label,
                "reason": reason,
                "rerank_score": d.metadata.get("rerank_score"),
            }
            for d, label, reason in graded
        ]
        counts = {k: sum(1 for _, l, _ in graded if l == k) for k in ("correct", "ambiguous", "incorrect")}
        return {
            "documents": keep,
            "grades": info,
            "verdict": verdict,
            "trace": [f"grade ({cfg.grading}): {counts} -> verdict={verdict.upper()}"],
        }

    def _refine(self, state: FinState) -> dict:
        docs = state["documents"]
        texts = self.llm.refine(state["question"], docs)
        refined = []
        for d, text in zip(docs, texts):
            text = (text or "").strip()
            if not text:
                continue
            header = d.page_content.split("\n", 1)[0] if d.page_content.startswith("[") else ""
            body = text if text.startswith("[") or not header else f"{header}\n{text}"
            refined.append(Document(page_content=body, metadata={**d.metadata, "refined": True}))
        return {"documents": refined, "trace": [f"refine: kept {len(refined)}/{len(docs)} passages (verbatim extraction)"]}

    def _web_search(self, state: FinState) -> dict:
        q, rq, cfg = state["question"], state["query"], self.config
        if cfg.use_query_analysis:
            query = self.llm.rewrite_for_web(q, self._company_names(rq), period_label(rq))
        else:
            query = q
        domains = None
        if cfg.web == "trusted":
            ir = [self.universe.get(t).ir_domain for t in rq.tickers if self.universe and self.universe.get(t)]
            domains = trusted_domains([d for d in ir if d], include_news=rq.needs_news)
        hits = self.web.search(query, domains, rq.needs_news, cfg.web_max_results)
        graded = self._grade_docs(q, rq, hits) if cfg.grading != "none" else [(d, "correct", "") for d in hits]
        kept = [d for d, label, _ in graded if label != "incorrect"]
        return {
            "documents": state.get("documents", []) + kept,
            "web_used": bool(kept),
            "trace": [
                f"web_search ({cfg.web}): query='{query}'; {len(hits)} results, {len(kept)} kept after grading"
            ],
        }

    def compose_answer(
        self, question: str, docs: list[Document], tools: list[ToolResult], advice: bool = False
    ) -> dict:
        """Generation step, also used directly by the report generator."""
        docs = docs[: self.config.gen_k]
        context, cmap = build_context(docs, tools)
        answer = normalize_citations(self.llm.generate(question, context))
        cited = extract_cited_ids(answer)
        unverified = verify_numbers(answer, [context]) if self.config.verify_numbers else []
        if advice:
            answer += f"\n\n> {DISCLAIMER}"
        return {
            "answer": answer,
            "citations": sorted((cmap[i] for i in cited if i in cmap), key=lambda c: (not c.id.startswith("T"), int(c.id.lstrip("T")))),
            "invalid_ids": [i for i in cited if i not in cmap],
            "unverified": unverified,
            "context": context,
        }

    def _generate(self, state: FinState) -> dict:
        rq = state["query"]
        docs, tools = state.get("documents", []), state.get("tool_results", [])
        if not docs and not tools:
            # Hard guard from v1: no surviving evidence -> never call the generator.
            hint = " ".join(describe(self.catalog, t) for t in rq.tickers)
            return {
                "answer": "I couldn't find reliable evidence to answer this in the indexed filings"
                + (" or trusted web sources" if self._web_on else "")
                + f". {hint}".rstrip(),
                "citations": [],
                "verdict": "no_evidence",
                "trace": ["generate: hard guard - no evidence, generator not called"],
            }
        out = self.compose_answer(state["question"], docs, tools, advice=rq.asks_for_advice)
        out["trace"] = [
            f"generate: {min(len(docs), self.config.gen_k)} passages + {len(tools)} tool results; "
            f"cited {len(out['citations'])}; unverified numbers={out['unverified'] or 'none'}"
        ]
        if "verdict" not in state:
            out["verdict"] = "tools_only"
        return out

    # ------------------------------------------------------------------ routing
    def _route_after_tools(self, state: FinState) -> Literal["retrieve", "generate"]:
        return "retrieve" if state["query"].needs_documents or not state.get("tool_results") else "generate"

    def _route_after_grade(self, state: FinState) -> Literal["refine", "web_search", "generate"]:
        v = state["verdict"]
        if v == "skipped":
            return "generate"
        if v in ("correct", "ambiguous") and self.config.use_refinement:
            return "refine"
        if v == "correct":
            return "web_search" if self._wants_news(state) else "generate"
        return "web_search" if self._web_on else "generate"

    def _route_after_refine(self, state: FinState) -> Literal["web_search", "generate"]:
        need = state["verdict"] == "ambiguous" or not state["documents"] or state["query"].needs_news
        return "web_search" if need and self._web_on else "generate"

    def _build_graph(self):
        from langgraph.graph import END, START, StateGraph

        g = StateGraph(FinState)
        g.add_node("analyze", self._analyze)
        g.add_node("tools", self._run_tools)
        g.add_node("retrieve", self._retrieve)
        g.add_node("grade", self._grade)
        g.add_node("refine", self._refine)
        g.add_node("web_search", self._web_search)
        g.add_node("generate", self._generate)
        g.add_edge(START, "analyze")
        g.add_edge("analyze", "tools")
        g.add_conditional_edges("tools", self._route_after_tools, {"retrieve": "retrieve", "generate": "generate"})
        g.add_edge("retrieve", "grade")
        g.add_conditional_edges(
            "grade", self._route_after_grade, {"refine": "refine", "web_search": "web_search", "generate": "generate"}
        )
        g.add_conditional_edges("refine", self._route_after_refine, {"web_search": "web_search", "generate": "generate"})
        g.add_edge("web_search", "generate")
        g.add_edge("generate", END)
        return g.compile()

    # ------------------------------------------------------------------ public
    def ask(self, question: str, ticker_hint: str | None = None) -> AnswerResult:
        t0, calls0 = time.perf_counter(), self.llm.calls
        s = self.graph.invoke({"question": question, "ticker_hint": ticker_hint, "trace": []})
        rq: ResolvedQuery = s["query"]
        return AnswerResult(
            question=question,
            answer=s.get("answer", ""),
            citations=s.get("citations", []),
            verdict=s.get("verdict", "tools_only"),
            trace=s.get("trace", []),
            tickers=rq.tickers,
            fiscal_year=rq.fiscal_year,
            grades=s.get("grades", []),
            unverified_numbers=s.get("unverified", []),
            invalid_citation_ids=s.get("invalid_ids", []),
            web_used=s.get("web_used", False),
            filter_relaxed=s.get("filter_relaxed", False),
            retrieved=[
                {k: d.metadata.get(k) for k in ("chunk_id", "doc_name", "page", "rerank_score")}
                for d in s.get("retrieved", [])
            ],
            context=s.get("context", ""),
            tool_results=s.get("tool_results", []),
            latency_s=round(time.perf_counter() - t0, 2),
            llm_calls=self.llm.calls - calls0,
            variant=self.config.name,
        )

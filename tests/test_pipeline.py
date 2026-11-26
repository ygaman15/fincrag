"""
End-to-end tests of the LangGraph routing with fake components: no models,
no API keys, no network. Each test checks one CRAG path.
"""
from langchain_core.documents import Document

from finrag.config import VARIANTS
from finrag.graph.pipeline import FinRAGPipeline
from finrag.schemas import DocGrade, QueryAnalysis, ToolResult
from finrag.universe import Company, Universe

UNIVERSE = Universe(
    [
        Company("TCS", "TCS.NS", "Tata Consultancy Services", aliases=("TCS",), ir_domain="tcs.com"),
        Company("INFY", "INFY.NS", "Infosys", aliases=("Infosys",), ir_domain="infosys.com"),
    ]
)
CATALOG = {"TCS": {"annual_report": [[2023, 0, "TCS_AR_FY2023.pdf"], [2024, 0, "TCS_AR_FY2024.pdf"]]}}


def doc(cid, ticker="TCS", fy=2024, text="Revenue was 2,40,893 crore."):
    return Document(
        page_content=f"[{ticker} | Annual Report FY{fy % 100} | p.1]\n{text}",
        metadata={"chunk_id": cid, "ticker": ticker, "company": ticker, "doc_name": f"{ticker}_AR_FY{fy}.pdf",
                  "page": 1, "fiscal_year": fy, "section": "", "scope": "consolidated", "rerank_score": 0.9},
    )


class FakeRetriever:
    def __init__(self, docs):
        self.docs, self.calls = docs, []

    def search(self, query, where, recall_k, rerank_pool, top_n):
        self.calls.append(where)
        from finrag.retrieval.sparse import matches

        return [d for d in self.docs if matches(d.metadata, where)][:top_n]

    def latest(self, ticker, doc_type, n):
        return []


class FakeLLM:
    def __init__(self, analysis=None, grade_fn=None, answer="Revenue was ₹2,40,893 crore [1]."):
        self.analysis = analysis or QueryAnalysis()
        self.grade_fn = grade_fn or (lambda d: DocGrade(relevant=True, company_match="yes", period_match="yes", reason="ok"))
        self.answer = answer
        self.calls = 0
        self.generated_with = None

    def analyze(self, q):
        self.calls += 1
        return self.analysis

    def grade(self, q, docs, companies, period, scope):
        self.calls += len(docs)
        return [self.grade_fn(d) for d in docs]

    def refine(self, q, docs):
        self.calls += len(docs)
        return [d.page_content.split("\n", 1)[1] for d in docs]

    def rewrite_for_web(self, q, companies, period):
        return f"rewritten: {q}"

    def generate(self, q, context):
        self.calls += 1
        self.generated_with = context
        return self.answer


class FakeWeb:
    def __init__(self, docs=None):
        self.docs, self.queries = docs or [], []

    def search(self, query, domains, news, max_results):
        self.queries.append((query, domains, news))
        return self.docs


class FakeTools:
    def fundamentals(self, t):
        return ToolResult("fundamentals", t, f"{t} ratios", "| ROE (%) | 50.1 |", "computed")

    def technicals(self, t):
        return ToolResult("technicals", t, f"{t} technicals", "", "", error="no network")


def make(llm, docs=(), web=None, variant="fin_crag", tools=None):
    return FinRAGPipeline(FakeRetriever(list(docs)), llm, tools or FakeTools(), web, UNIVERSE, CATALOG, VARIANTS[variant])


def test_correct_path_filters_refines_and_cites():
    llm = FakeLLM(QueryAnalysis(companies=["TCS"], fiscal_year=2024, period_reference="explicit"))
    web = FakeWeb()
    p = make(llm, [doc("a"), doc("b", ticker="INFY")], web)
    r = p.ask("What was TCS revenue in FY2024?")
    assert r.verdict == "correct"
    assert p.retriever.calls[0] == {"ticker": ["TCS"], "fiscal_year": [2024, 2025]}
    assert [c.doc_name for c in r.citations] == ["TCS_AR_FY2024.pdf"]
    assert r.unverified_numbers == []
    assert web.queries == []                         # correct -> no web search
    assert any(t.startswith("refine") for t in r.trace)


def test_wrong_company_is_rejected_without_llm_call():
    llm = FakeLLM(QueryAnalysis(companies=["TCS"]))
    p = make(llm, [doc("x", ticker="INFY")], FakeWeb())
    p.retriever.search = lambda *a, **k: [doc("x", ticker="INFY")]   # simulate a leaky retriever
    r = p.ask("TCS revenue?")
    assert r.grades[0]["label"] == "incorrect" and "metadata" in r.grades[0]["reason"]
    assert r.verdict in ("incorrect", "no_evidence")


def test_incorrect_goes_to_trusted_web_and_grades_results():
    web_doc = Document(page_content="[Web]\nTCS FY24 revenue 2,40,893 crore", metadata={
        "source_type": "web_filing", "url": "https://www.bseindia.com/x", "title": "BSE", "chunk_id": "w"})
    llm = FakeLLM(
        QueryAnalysis(companies=["TCS"], fiscal_year=2024, period_reference="explicit"),
        grade_fn=lambda d: DocGrade(relevant="source_type" in d.metadata, company_match="yes", period_match="yes", reason=""),
    )
    web = FakeWeb([web_doc])
    r = make(llm, [doc("a")], web).ask("TCS FY2024 revenue?")
    assert r.verdict == "incorrect" and r.web_used
    query, domains, news = web.queries[0]
    assert query.startswith("rewritten") and "bseindia.com" in domains and "tcs.com" in domains
    assert "moneycontrol.com" not in domains          # news sites only when news is asked
    assert r.citations[0].source_type == "web_filing"


def test_ambiguous_refines_and_also_searches_web():
    llm = FakeLLM(
        QueryAnalysis(companies=["TCS"], fiscal_year=2024, period_reference="explicit"),
        grade_fn=lambda d: DocGrade(relevant=True, company_match="yes", period_match="unclear", reason=""),
    )
    web = FakeWeb([])
    r = make(llm, [doc("a")], web).ask("TCS FY2024 revenue?")
    assert r.verdict == "ambiguous" and len(web.queries) == 1
    assert len(r.citations) == 1                     # refined ambiguous doc still usable


def test_hard_guard_never_calls_generator():
    llm = FakeLLM(QueryAnalysis(companies=["TCS"]), grade_fn=lambda d: DocGrade(relevant=False, company_match="yes", period_match="yes", reason=""))
    r = make(llm, [doc("a")], web=None).ask("TCS revenue?")
    assert r.verdict == "no_evidence" and llm.generated_with is None
    assert "Indexed for TCS" in r.answer


def test_tools_only_route_skips_retrieval_and_drops_failed_tools():
    llm = FakeLLM(
        QueryAnalysis(companies=["TCS"], needs_fundamentals=True, needs_technicals=True, needs_documents=False),
        answer="ROE was 50.1% [T1].",
    )
    p = make(llm, [doc("a")])
    r = p.ask("What is TCS's ROE trend and RSI?")
    assert r.verdict == "tools_only" and p.retriever.calls == []
    assert [t.tool for t in r.tool_results] == ["fundamentals"]          # failed technicals dropped
    assert r.citations[0].source_type == "tool" and r.unverified_numbers == []


def test_latest_period_resolved_from_catalog():
    llm = FakeLLM(QueryAnalysis(companies=["TCS"], period_reference="latest"))
    p = make(llm, [doc("a")])
    r = p.ask("What did TCS say in its latest annual report?")
    assert r.fiscal_year == 2024 and "latest indexed" in r.trace[0]


def test_filter_relaxes_when_too_few_hits():
    llm = FakeLLM(QueryAnalysis(companies=["TCS"], fiscal_year=2020, period_reference="explicit"))
    p = make(llm, [doc("a")])
    r = p.ask("TCS revenue FY2020?")
    assert r.filter_relaxed and p.retriever.calls[1] == {"ticker": ["TCS"]}


def test_ticker_hint_used_when_question_names_no_company():
    llm = FakeLLM(QueryAnalysis())
    r = make(llm, [doc("a")]).ask("What are the key risks?", ticker_hint="TCS")
    assert r.tickers == ["TCS"]


def test_advice_question_gets_disclaimer():
    llm = FakeLLM(QueryAnalysis(companies=["TCS"], asks_for_advice=True), answer="Factors to weigh include margins [1].")
    r = make(llm, [doc("a")]).ask("Should I buy TCS?")
    assert "not investment advice" in r.answer


def test_vanilla_variant_skips_analysis_grading_and_web():
    llm = FakeLLM()
    web = FakeWeb()
    p = make(llm, [doc("a"), doc("b", ticker="INFY")], web, variant="vanilla")
    r = p.ask("TCS revenue?")
    assert r.verdict == "skipped" and web.queries == [] and p.retriever.calls == [None]
    assert llm.calls == 1                             # generation only


def test_generic_crag_variant_uses_binary_grading_and_open_web():
    llm = FakeLLM(grade_fn=lambda d: DocGrade(relevant=False, company_match="yes", period_match="yes", reason=""))
    web = FakeWeb([])
    make(llm, [doc("a")], web, variant="generic_crag").ask("TCS revenue?")
    query, domains, _ = web.queries[0]
    assert query == "TCS revenue?" and domains is None

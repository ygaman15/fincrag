"""Evaluation runner: metrics, grader stability, and resume after interruption (fake pipeline, no API calls)."""
import itertools
import json

import pytest

import finrag.evaluation.run_eval as ev
from finrag.schemas import DocGrade, QueryAnalysis
from test_pipeline import FakeLLM, doc, make

ITEMS = [
    {"id": "q01", "type": "numeric", "question": "TCS revenue FY2024?", "reference_answer": "₹2,40,893 crore",
     "reference_numbers": [240893],
     "reference_sources": [{"doc_name": "TCS_AR_FY2024.pdf"}]},
    {"id": "q02", "type": "unanswerable", "question": "TCS guidance for FY2031?"},
]


class FakeJudge:
    def invoke(self, _):
        return ev.JudgeScore(faithfulness=5, correctness=4, citation_quality=5, gave_advice=False, reason="ok")


@pytest.fixture
def setup(tmp_path, monkeypatch):
    flip = itertools.cycle([True, True, False])  # chunk "b" sometimes flips: a deliberately unstable grader

    def grade(d):
        ok = d.metadata["chunk_id"] == "a" or next(flip)
        return DocGrade(relevant=ok, company_match="yes", period_match="yes", reason="")

    llm = FakeLLM(QueryAnalysis(companies=["TCS"]), grade_fn=grade, answer="Revenue was ₹2,40,893 crore [1].")
    pipe = make(llm, [doc("a"), doc("b", text="Other text 7,000.")])
    monkeypatch.setattr("finrag.factory.build_pipeline", lambda: pipe)
    monkeypatch.setattr(ev, "make_judge", lambda: FakeJudge())
    testset = tmp_path / "t.jsonl"
    testset.write_text("// comment line\n" + "\n".join(json.dumps(i) for i in ITEMS))
    return testset, tmp_path / "out", pipe


def test_metrics_stability_and_resume(setup):
    testset, out, _ = setup
    rows = ev.run(testset, ["vanilla", "fin_crag"], out, stability_repeats=2)
    assert len(rows) == 2 * 2 + 2 * 2                      # 2 variants x 2 questions + 2 extra fin_crag repeats x 2
    first = [r for r in rows if r["variant"] == "fin_crag" and r["id"] == "q01" and r["repeat"] == 0][0]
    assert first["retrieval_hit"] == 1.0 and first["numeric_acc"] == 1.0 and first["correctness"] == 4
    assert "correctness" not in [r for r in rows if r["repeat"] == 1][0]          # repeats are not judged

    st = ev.grader_stability(rows)["fin_crag"]
    assert st["repeats"] == 3 and st["grade_agreement"] < 1.0 and "q01" in st["questions_with_flips"]
    summary = (out / "summary.md").read_text()
    assert "Grader stability" in summary and "fin_crag" in summary

    again = ev.run(testset, ["vanilla", "fin_crag"], out, stability_repeats=2)
    assert len(again) == len(rows)                          # resume: nothing re-run


def test_stops_cleanly_and_resumes_after_error(setup, monkeypatch):
    from finrag.graph.pipeline import FinRAGPipeline

    testset, out, _ = setup
    real_ask, calls = FinRAGPipeline.ask, {"n": 0}

    def flaky(self, q, ticker_hint=None):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("429 rate limit")
        return real_ask(self, q, ticker_hint)

    monkeypatch.setattr(FinRAGPipeline, "ask", flaky)
    assert len(ev.run(testset, ["fin_crag"], out)) == 1     # stopped after the first, progress kept
    assert len(ev.run(testset, ["fin_crag"], out)) == 2     # rerun finishes the rest


def test_correctness_only_counted_where_a_reference_exists(setup):
    testset, out, _ = setup
    rows = ev.run(testset, ["fin_crag"], out)
    by_id = {r["id"]: r for r in rows}
    assert by_id["q01"]["correctness"] == 4 and by_id["q02"]["correctness"] is None


def test_strict_llm_raises_instead_of_degrading():
    from langchain_core.runnables import RunnableLambda

    from finrag.graph.llm import FinLLM

    def boom(_):
        raise RuntimeError("429 tokens per day")

    class Failing:
        def with_structured_output(self, _):
            return RunnableLambda(boom)

    llm = FinLLM(grader=Failing(), generator=RunnableLambda(boom))
    assert llm.analyze("q").companies == []                # app mode: falls back to defaults
    llm.strict = True
    with pytest.raises(RuntimeError, match="429"):         # evaluation mode: fails loudly
        llm.analyze("q")
    with pytest.raises(RuntimeError, match="429"):
        llm.grade("q", [doc("a")], "TCS", "FY2025", "consolidated")


def test_partial_variant_compared_only_on_shared_questions():
    rows = [
        {"variant": "vanilla", "id": "q01", "type": "numeric", "numeric_acc": 0.0},
        {"variant": "vanilla", "id": "q02", "type": "narrative", "numeric_acc": None},
        {"variant": "fin_crag", "id": "q01", "type": "numeric", "numeric_acc": 1.0},
    ]
    summary = ev.summarise(rows)
    assert "Compared on the 1 questions completed by every variant" in summary
    assert "narrative" not in summary

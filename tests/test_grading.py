import pytest

from finrag.graph.grading import aggregate, label_binary, label_three_way, ticker_mismatch
from finrag.schemas import DocGrade


def g(relevant=True, company="yes", period="yes"):
    return DocGrade(relevant=relevant, company_match=company, period_match=period, reason="")


@pytest.mark.parametrize(
    "grade, label",
    [
        (g(), "correct"),
        (g(period="not_applicable"), "correct"),
        (g(relevant=False), "incorrect"),
        (g(company="no"), "incorrect"),
        (g(period="no"), "incorrect"),
        (g(company="unclear"), "ambiguous"),
        (g(period="unclear"), "ambiguous"),
    ],
)
def test_three_way_labels(grade, label):
    assert label_three_way(grade) == label


def test_binary_ignores_company_and_period():
    assert label_binary(g(company="no", period="no")) == "correct"


def test_crag_aggregation_rule():
    assert aggregate(["incorrect", "ambiguous", "correct"]) == "correct"
    assert aggregate(["incorrect", "incorrect"]) == "incorrect"
    assert aggregate(["incorrect", "ambiguous"]) == "ambiguous"
    assert aggregate([]) == "incorrect"


def test_ticker_precheck():
    assert ticker_mismatch({"ticker": "INFY"}, ["TCS"])
    assert not ticker_mismatch({"ticker": "TCS"}, ["TCS", "INFY"])
    assert not ticker_mismatch({"url": "https://x"}, ["TCS"])     # web docs go to the LLM
    assert not ticker_mismatch({"ticker": "INFY"}, [])            # no target company known

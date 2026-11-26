"""API contract test with the fake pipeline (no models, no network)."""
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import finrag.api as api  # noqa: E402
from finrag.schemas import QueryAnalysis  # noqa: E402
from test_pipeline import FakeLLM, doc, make  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    pipe = make(FakeLLM(QueryAnalysis(companies=["TCS"], needs_fundamentals=True)), [doc("a")])
    monkeypatch.setattr(api, "build_pipeline", lambda: pipe)
    with TestClient(api.app) as c:
        yield c


def test_ask_returns_strict_json(client):
    r = client.post("/ask", json={"question": "What was TCS revenue?"})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] == "correct" and body["citations"][0]["doc_name"] == "TCS_AR_FY2024.pdf"
    assert "context" not in body and "disclaimer" in body


def test_unknown_ticker_and_variant(client):
    assert client.post("/ask", json={"question": "risks?", "ticker": "ZZZ"}).status_code == 404
    assert client.post("/ask", json={"question": "risks?", "variant": "nope"}).status_code == 400


def test_live_ablation_variant(client):
    assert client.post("/ask", json={"question": "TCS revenue?", "variant": "vanilla"}).json()["verdict"] == "skipped"

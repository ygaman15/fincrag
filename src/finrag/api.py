"""
REST API.

    uvicorn finrag.api:app --host 0.0.0.0 --port 8000
    open http://localhost:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import DISCLAIMER, VARIANTS
from .factory import build_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    ticker: str | None = Field(None, description="Optional company context if the question doesn't name one")
    variant: str = Field("fin_crag", description="fin_crag | generic_crag | vanilla (for live ablation demos)")


@asynccontextmanager
async def lifespan(_: FastAPI):
    build_pipeline()  # load models once at startup
    yield


app = FastAPI(title="FinCRAG Stock Research Assistant", version="2.0", lifespan=lifespan)


def _pipeline(variant: str = "fin_crag"):
    if variant not in VARIANTS:
        raise HTTPException(400, f"variant must be one of {list(VARIANTS)}")
    base = build_pipeline()
    return base if variant == base.config.name else base.with_config(VARIANTS[variant])


def _ticker(ticker: str) -> str:
    t = ticker.upper()
    if build_pipeline().universe.get(t) is None:
        raise HTTPException(404, f"{t} is not in the company universe")
    return t


@app.get("/health")
def health():
    p = build_pipeline()
    return {"status": "ok", "companies": len(p.universe.all()), "web_fallback": p.web is not None}


@app.get("/companies")
def companies():
    return [
        {"ticker": c.ticker, "name": c.name, "sector": c.sector}
        for c in build_pipeline().universe.all()
    ]


@app.post("/ask")
def ask(req: AskRequest):
    ticker = _ticker(req.ticker) if req.ticker else None
    result = _pipeline(req.variant).ask(req.question, ticker_hint=ticker)
    out = result.to_dict()
    out.pop("context", None)
    out["disclaimer"] = DISCLAIMER
    return out


@app.get("/fundamentals/{ticker}")
def fundamentals(ticker: str):
    r = build_pipeline().tools.fundamentals(_ticker(ticker))
    if r.error:
        raise HTTPException(502, f"fundamentals unavailable: {r.error}")
    return {"markdown": r.content, "data": r.data, "source": r.source}


@app.get("/technicals/{ticker}")
def technicals(ticker: str):
    r = build_pipeline().tools.technicals(_ticker(ticker))
    if r.error:
        raise HTTPException(502, f"technicals unavailable: {r.error}")
    return {"markdown": r.content, "data": r.data, "source": r.source}


@app.post("/report/{ticker}")
def report(ticker: str, include_news: bool = True):
    from .report import generate_report

    rep = generate_report(build_pipeline(), _ticker(ticker), include_news=include_news)
    return {"ticker": rep.ticker, "company": rep.company, "fiscal_year": rep.fiscal_year, "markdown": rep.to_markdown()}

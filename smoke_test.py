"""
Checks the external services before you ingest any PDFs.

Run from the fin-crag folder with the venv active:
    python smoke_test.py

  1. Groq: asks the query analyzer to parse one question
  2. Financial data: loads every Screener export in data/financials/ and computes ratios
  3. Daily prices: one plain HTTPS request for TCS prices (no yfinance)
  4. Tavily: one web search restricted to BSE, NSE and tcs.com (skipped if no key)
Nothing is written except the price cache in data/cache/.
"""
import os
import traceback

from finrag import config  # noqa: F401  (loads .env)


def check(name, fn):
    print(f"\n=== {name} ===")
    try:
        fn()
        print(f"PASS: {name}")
    except Exception:
        traceback.print_exc()
        print(f"FAIL: {name} (copy the error above into the chat)")


def groq():
    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is empty in .env")
    from finrag.graph.llm import FinLLM

    result = FinLLM().analyze("Why did TCS net profit fall in Q2FY27 compared to last year?")
    print(result)
    if not result.companies:
        raise RuntimeError("Analyzer returned defaults; look for a warning line above")


def tools():
    from finrag.tools.market_data import MarketData
    from finrag.tools.service import ToolService
    from finrag.universe import Universe

    u = Universe.load()
    return u, ToolService(u, MarketData(u))


def financials():
    files = sorted(config.FINANCIALS_DIR.glob("*.xlsx"))
    if not files:
        raise RuntimeError(f"No Screener exports in {config.FINANCIALS_DIR}; see data/financials/README.md")
    _, service = tools()
    for f in files:
        result = service.fundamentals(f.stem.upper())
        if result.error:
            raise RuntimeError(f"{f.name}: {result.error}")
        print(result.content.split("\n\n**Quarterly")[0], end="\n\n")


def prices():
    _, service = tools()
    px = service.market.prices("TCS", "2y")
    print(f"{len(px)} daily rows, last close {px['Close'].iloc[-1]:,.2f} on {px.index[-1]:%d %b %Y}")
    result = service.technicals("TCS")
    if result.error:
        raise RuntimeError(result.error)
    print(result.content)


def tavily():
    if not os.getenv("TAVILY_API_KEY"):
        print("TAVILY_API_KEY not set; web fallback will be off. Skipping.")
        return
    from finrag.retrieval.web import TavilyWebSearch

    hits = TavilyWebSearch().search(
        "Tata Consultancy Services quarterly results", ["bseindia.com", "nseindia.com", "tcs.com"], False, 3
    )
    if not hits:
        raise RuntimeError("No results returned")
    for d in hits:
        print(d.metadata["source_type"], d.metadata["url"])


if __name__ == "__main__":
    check("Groq LLM", groq)
    check("Financial data (Screener exports)", financials)
    check("Daily prices", prices)
    check("Tavily web search", tavily)

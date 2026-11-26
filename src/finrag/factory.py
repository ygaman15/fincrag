"""Wire the real components together. Tests build the pipeline with fakes instead."""
from __future__ import annotations

import logging
import os
from functools import lru_cache

from .catalog import load_catalog
from .config import VARIANTS, index_dir_for
from .graph.llm import FinLLM
from .graph.pipeline import FinRAGPipeline
from .retrieval.hybrid import HybridRetriever
from .tools.market_data import MarketData
from .tools.service import ToolService
from .universe import Universe

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def build_pipeline(variant: str = "fin_crag") -> FinRAGPipeline:
    universe = Universe.load()
    retriever = HybridRetriever()
    catalog = load_catalog(index_dir_for() / "catalog.json")
    tools = ToolService(universe, MarketData(universe))
    web = None
    if os.getenv("TAVILY_API_KEY"):
        from .retrieval.web import TavilyWebSearch

        web = TavilyWebSearch()
    else:
        log.warning("TAVILY_API_KEY not set: web fallback disabled")
    return FinRAGPipeline(
        retriever=retriever,
        llm=FinLLM(),
        tools=tools,
        web=web,
        universe=universe,
        catalog=catalog,
        config=VARIANTS[variant],
    )

"""
Corrective web fallback, restricted to trusted sources.

v1 searched the open web. For investment research that invites stale figures,
rumours and SEO content, so in "trusted" mode the search is limited to exchange
filings, regulators, the company's own investor-relations site and (only when
the question is about news) a short list of financial newspapers. Every result
is labelled web_filing or web_news so the answer can say which it relied on.
"""
from __future__ import annotations

import logging
import os
from typing import Protocol
from urllib.parse import urlparse

from langchain_core.documents import Document

from ..config import NEWS_DOMAINS, TRUSTED_FILING_DOMAINS

log = logging.getLogger(__name__)


class WebSearch(Protocol):
    def search(self, query: str, domains: list[str] | None, news: bool, max_results: int) -> list[Document]: ...


def _domain(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def source_tier(url: str, filing_domains: list[str]) -> str:
    host = _domain(url)
    return "web_filing" if any(host == d or host.endswith("." + d) for d in filing_domains) else "web_news"


def trusted_domains(ir_domains: list[str], include_news: bool) -> list[str]:
    domains = TRUSTED_FILING_DOMAINS + [d for d in ir_domains if d]
    return domains + (NEWS_DOMAINS if include_news else [])


class TavilyWebSearch:
    def __init__(self, api_key: str | None = None):
        from tavily import TavilyClient

        key = api_key or os.getenv("TAVILY_API_KEY")
        if not key:
            raise RuntimeError("TAVILY_API_KEY is not set")
        self.client = TavilyClient(api_key=key)

    def search(
        self, query: str, domains: list[str] | None = None, news: bool = False, max_results: int = 5
    ) -> list[Document]:
        kwargs = {"query": query, "max_results": max_results, "search_depth": "advanced"}
        if domains:
            kwargs["include_domains"] = domains
        if news:
            kwargs["topic"] = "news"
        try:
            response = self.client.search(**kwargs)
        except Exception as exc:
            log.warning("web search failed: %s", exc)
            return []
        filing_domains = [d for d in (domains or []) if d not in NEWS_DOMAINS] or TRUSTED_FILING_DOMAINS
        docs = []
        for r in response.get("results", []):
            content = (r.get("content") or "").strip()
            url = r.get("url", "")
            if not content:
                continue
            title = r.get("title", "") or _domain(url)
            docs.append(
                Document(
                    page_content=f"[Web: {title} | {_domain(url)}]\n{content}",
                    metadata={
                        "source_type": source_tier(url, filing_domains),
                        "url": url,
                        "title": title,
                        "published_date": r.get("published_date", ""),
                        "chunk_id": url,
                    },
                )
            )
        return docs

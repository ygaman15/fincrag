"""
Sparse retrieval + fusion utilities (pure Python, unit-tested).

LangChain's BM25Retriever cannot filter by metadata, so a company/period
filter would only apply to the dense side. FilterableBM25 applies the same
filter to both retrievers.

Filters use one simple format everywhere:
    {"ticker": ["TCS", "INFY"], "fiscal_year": [2024, 2025], "doc_type": "annual_report"}
A list means "any of"; a scalar means "equals".
"""
from __future__ import annotations

import re
from typing import Any

from langchain_core.documents import Document

Filter = dict[str, Any]

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were "
    "what which who why how with did does do during their there than".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower().replace(",", "")) if t not in _STOP]


def matches(meta: dict, where: Filter | None) -> bool:
    if not where:
        return True
    for key, cond in where.items():
        value = meta.get(key)
        if isinstance(cond, (list, tuple, set)):
            if value not in cond:
                return False
        elif value != cond:
            return False
    return True


def to_chroma_where(where: Filter | None) -> dict | None:
    """Translate the simple filter format into Chroma's operator syntax."""
    if not where:
        return None
    clauses = []
    for key, cond in where.items():
        if isinstance(cond, (list, tuple, set)):
            cond = list(cond)
            clauses.append({key: {"$eq": cond[0]}} if len(cond) == 1 else {key: {"$in": cond}})
        else:
            clauses.append({key: {"$eq": cond}})
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class FilterableBM25:
    def __init__(self, docs: list[Document]):
        from rank_bm25 import BM25Okapi

        self.docs = docs
        corpus = [tokenize(d.page_content) for d in docs]
        self._bm25 = BM25Okapi(corpus) if docs else None

    def search(self, query: str, k: int, where: Filter | None = None) -> list[tuple[Document, float]]:
        if self._bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out: list[tuple[Document, float]] = []
        for i in order:
            if scores[i] <= 0:
                break
            if matches(self.docs[i].metadata, where):
                out.append((self.docs[i], float(scores[i])))
                if len(out) >= k:
                    break
        return out


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """RRF: score(d) = sum over lists of 1 / (k + rank). Robust to incomparable score scales."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

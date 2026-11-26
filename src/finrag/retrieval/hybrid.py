"""
Hybrid retrieval: filtered dense + filtered BM25 -> RRF fusion -> cross-encoder rerank.

Changes from v1:
* the same metadata filter is applied to both retrievers;
* fusion uses Reciprocal Rank Fusion instead of concatenation, so the rerank
  pool is ordered sensibly when it has to be cut;
* the persistent Chroma index is loaded, not rebuilt on every start.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Protocol

from langchain_core.documents import Document

from ..config import DEVICE, EMBEDDING_MODEL, RERANKER_MODEL, index_dir_for
from .sparse import Filter, FilterableBM25, matches, reciprocal_rank_fusion, to_chroma_where

log = logging.getLogger(__name__)


class Retriever(Protocol):
    def search(self, query: str, where: Filter | None, recall_k: int, rerank_pool: int, top_n: int) -> list[Document]: ...

    def latest(self, ticker: str, doc_type: str, n: int) -> list[Document]: ...


def load_chunks(path: Path) -> list[Document]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs.append(Document(page_content=row["page_content"], metadata=row["metadata"]))
    return docs


class HybridRetriever:
    def __init__(self, index_dir: Path | None = None, embedding_model: str = EMBEDDING_MODEL):
        from langchain_chroma import Chroma
        from langchain_huggingface import HuggingFaceEmbeddings
        from sentence_transformers import CrossEncoder

        from ..ingestion.ingest import COLLECTION

        index_dir = index_dir or index_dir_for(embedding_model)
        chunks_path = index_dir / "chunks.jsonl"
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"No index at {index_dir}. Run: python -m finrag.ingestion.ingest"
            )
        self.docs = load_chunks(chunks_path)
        self.by_id = {d.metadata["chunk_id"]: d for d in self.docs}
        self.bm25 = FilterableBM25(self.docs)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": DEVICE},
            encode_kwargs={"normalize_embeddings": True},
        )
        self.store = Chroma(
            collection_name=COLLECTION,
            embedding_function=self.embeddings,
            persist_directory=str(index_dir / "chroma"),
        )
        self.reranker = CrossEncoder(RERANKER_MODEL, device=DEVICE)
        log.info("retriever ready: %d chunks", len(self.docs))

    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        where: Filter | None = None,
        recall_k: int = 20,
        rerank_pool: int = 24,
        top_n: int = 6,
    ) -> list[Document]:
        dense = self.store.similarity_search(query, k=recall_k, filter=to_chroma_where(where))
        sparse = self.bm25.search(query, k=recall_k, where=where)
        fused = reciprocal_rank_fusion(
            [[d.metadata["chunk_id"] for d in dense], [d.metadata["chunk_id"] for d, _ in sparse]]
        )
        pool = [self.by_id[cid] for cid, _ in fused[:rerank_pool] if cid in self.by_id]
        if not pool:
            return []
        scores = self.reranker.predict([(query, d.page_content) for d in pool], batch_size=16)
        ranked = sorted(zip(pool, scores), key=lambda x: float(x[1]), reverse=True)[:top_n]
        return [
            Document(page_content=d.page_content, metadata={**d.metadata, "rerank_score": round(float(s), 4)})
            for d, s in ranked
        ]

    def latest(self, ticker: str, doc_type: str, n: int = 8) -> list[Document]:
        """Most recent documents of a type (first chunk of each), newest first."""
        firsts: dict[str, Document] = {}
        for d in self.docs:
            m = d.metadata
            if matches(m, {"ticker": ticker, "doc_type": doc_type}) and m["doc_name"] not in firsts:
                firsts[m["doc_name"]] = d
        key = lambda d: (d.metadata.get("filing_date", ""), d.metadata["fiscal_year"], d.metadata["fiscal_quarter"])  # noqa: E731
        return sorted(firsts.values(), key=key, reverse=True)[:n]

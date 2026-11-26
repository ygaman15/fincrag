from langchain_core.documents import Document

from finrag.retrieval.sparse import FilterableBM25, matches, reciprocal_rank_fusion, to_chroma_where, tokenize


def test_tokenize_keeps_numbers_and_drops_commas():
    assert tokenize("Revenue of 2,40,893 crore, margin 24.3%") == ["revenue", "240893", "crore", "margin", "24.3"]


def test_filters():
    meta = {"ticker": "TCS", "fiscal_year": 2024}
    assert matches(meta, {"ticker": ["TCS", "INFY"], "fiscal_year": [2024, 2025]})
    assert not matches(meta, {"ticker": "INFY"})
    assert to_chroma_where({"ticker": ["TCS"]}) == {"ticker": {"$eq": "TCS"}}
    assert to_chroma_where({"ticker": ["TCS", "INFY"], "fiscal_year": 2024}) == {
        "$and": [{"ticker": {"$in": ["TCS", "INFY"]}}, {"fiscal_year": {"$eq": 2024}}]
    }
    assert to_chroma_where(None) is None


def test_bm25_respects_filter():
    docs = [
        Document(page_content="TCS attrition fell in FY24", metadata={"ticker": "TCS", "chunk_id": "a"}),
        Document(page_content="Infosys attrition fell in FY24", metadata={"ticker": "INFY", "chunk_id": "b"}),
        Document(page_content="unrelated dividend text", metadata={"ticker": "TCS", "chunk_id": "c"}),
    ]
    bm = FilterableBM25(docs)
    hits = bm.search("attrition", k=5, where={"ticker": "INFY"})
    assert [d.metadata["chunk_id"] for d, _ in hits] == ["b"]


def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]]))
    assert max(fused, key=fused.get) == "b"

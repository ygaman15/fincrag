"""
Build the index.

    python -m finrag.ingestion.ingest                 # full rebuild from data/raw
    python -m finrag.ingestion.ingest --classify      # + tag announcements with the trained classifier
    python -m finrag.ingestion.ingest --sentiment     # + FinBERT sentiment on announcements

Outputs (under data/index/<embedding-model>/):
    chroma/          dense vectors + metadata
    chunks.jsonl     every chunk (BM25 is rebuilt from this at load time)
    catalog.json     what is indexed per ticker
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

from langchain_core.documents import Document

from ..catalog import build_catalog, save_catalog
from ..config import EMBEDDING_MODEL, MODELS_DIR, RAW_DIR, index_dir_for
from ..universe import Universe
from .chunker import build_chunks, make_splitter
from .metadata import parse_filename
from .pdf_parser import parse_pdf

log = logging.getLogger("finrag.ingest")
COLLECTION = "filings"


def _announcement_text(chunks: list[Document], limit: int = 2000) -> str:
    """First part of an announcement, header stripped, for classification."""
    body = " ".join(c.page_content.split("\n", 1)[-1] for c in chunks if c.metadata["page"] <= 2)
    return body[:limit]


def ingest(
    raw_dir: Path, classify: bool = False, sentiment: bool = False, classifier_dir: Path = MODELS_DIR / "announcement_clf"
) -> Path:
    universe = Universe.load()
    out = index_dir_for(EMBEDDING_MODEL)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    pdfs = sorted(raw_dir.rglob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {raw_dir}. See README > Data collection.")

    splitter = make_splitter(EMBEDDING_MODEL)
    classifier = sentiment_model = None
    if classify:
        from ..ml.announcement_classifier import AnnouncementClassifier

        classifier = AnnouncementClassifier.load(classifier_dir)
    if sentiment:
        from ..ml.sentiment import FinSentiment

        sentiment_model = FinSentiment()

    all_chunks: list[Document] = []
    for pdf in pdfs:
        try:
            meta = parse_filename(pdf)
        except ValueError as exc:
            log.warning("skipping %s", exc)
            continue
        company = universe.get(meta.ticker)
        if company is None:
            log.warning("skipping %s: ticker %s not in universe.yaml", pdf.name, meta.ticker)
            continue
        chunks = build_chunks(parse_pdf(pdf), meta, company.name, splitter)
        if meta.doc_type == "announcement" and chunks:
            text = _announcement_text(chunks)
            tags = {}
            if classifier:
                tags["event_type"] = classifier.predict([text])[0]
            if sentiment_model:
                tags["sentiment"] = sentiment_model.predict([text])[0]["label"]
            for c in chunks:
                c.metadata.update(tags)
        log.info("%s -> %d chunks", pdf.name, len(chunks))
        all_chunks.extend(chunks)

    if not all_chunks:
        raise SystemExit("No chunks produced. Check file names and that PDFs contain text.")

    # 1. chunk store (source of truth for BM25 and 'latest documents' queries)
    with open(out / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps({"page_content": c.page_content, "metadata": c.metadata}) + "\n")

    # 2. catalog
    save_catalog(build_catalog(c.metadata for c in all_chunks), out / "catalog.json")

    # 3. dense index
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    from ..config import DEVICE

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
    store = Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(out / "chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )
    batch = 128
    for i in range(0, len(all_chunks), batch):
        part = all_chunks[i : i + batch]
        store.add_documents(part, ids=[c.metadata["chunk_id"] for c in part])
        log.info("embedded %d/%d", min(i + batch, len(all_chunks)), len(all_chunks))

    log.info("Index ready at %s (%d chunks from %d files)", out, len(all_chunks), len(pdfs))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--classify", action="store_true", help="tag announcements with event type")
    ap.add_argument("--sentiment", action="store_true", help="tag announcements with FinBERT sentiment")
    ap.add_argument("--classifier", type=Path, default=MODELS_DIR / "announcement_clf", help="trained classifier folder")
    args = ap.parse_args()
    ingest(args.raw, classify=args.classify, sentiment=args.sentiment, classifier_dir=args.classifier)


if __name__ == "__main__":
    main()

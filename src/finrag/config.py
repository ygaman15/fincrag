"""
Central configuration.

Everything tunable lives here so that every ablation in the evaluation is a
one-line change (see VARIANTS at the bottom).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

try:  # optional: .env support
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("FINRAG_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"                 # PDFs named by the convention in README
INDEX_ROOT = DATA_DIR / "index"            # one sub-folder per embedding model
CACHE_DIR = DATA_DIR / "cache"             # market-data cache
MODELS_DIR = DATA_DIR / "models"           # trained classifiers
FINANCIALS_DIR = DATA_DIR / "financials"   # optional CSV overrides for statements
UNIVERSE_PATH = DATA_DIR / "universe.yaml"

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
# v1 used all-MiniLM-L6-v2, which truncates input at 256 word pieces.
# bge-base-en-v1.5 accepts 512 tokens; chunks are sized below that limit.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
GRADER_MODEL = os.getenv("GRADER_MODEL", "openai/gpt-oss-20b")
GENERATOR_MODEL = os.getenv("GENERATOR_MODEL", "openai/gpt-oss-120b")
# Judge from a different model family than the generator to limit self-preference bias.
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "llama-3.3-70b-versatile")
SENTIMENT_MODEL = os.getenv("SENTIMENT_MODEL", "ProsusAI/finbert")
DEVICE = os.getenv("DEVICE", "cpu")

# --------------------------------------------------------------------------
# Chunking (token counts use the embedding model's own tokenizer)
# --------------------------------------------------------------------------
CHUNK_TOKENS = 380          # + ~40-token contextual header stays under 512
CHUNK_OVERLAP_TOKENS = 60
TABLE_ROWS_PER_CHUNK = 20

# --------------------------------------------------------------------------
# Web fallback
# --------------------------------------------------------------------------
TRUSTED_FILING_DOMAINS = ["bseindia.com", "nseindia.com", "sebi.gov.in", "rbi.org.in"]
NEWS_DOMAINS = [
    "economictimes.indiatimes.com",
    "livemint.com",
    "business-standard.com",
    "moneycontrol.com",
    "thehindubusinessline.com",
    "reuters.com",
]

DISCLAIMER = (
    "This is AI-generated research for educational purposes only. It is not "
    "investment advice or a recommendation to buy, sell or hold any security."
)


def index_dir_for(embedding_model: str = EMBEDDING_MODEL) -> Path:
    """Each embedding model gets its own index, so ablations never mix vectors."""
    slug = re.sub(r"[^A-Za-z0-9]+", "_", embedding_model).strip("_").lower()
    return INDEX_ROOT / slug


# --------------------------------------------------------------------------
# Pipeline configuration + variants used in the evaluation
# --------------------------------------------------------------------------
GradingMode = Literal["none", "binary", "three_way"]
WebMode = Literal["off", "open", "trusted"]


@dataclass(frozen=True)
class PipelineConfig:
    name: str = "fin_crag"
    use_query_analysis: bool = True      # LLM extracts company / period / intent
    use_metadata_filter: bool = True     # filter retrieval by ticker + fiscal year
    use_tools: bool = True               # route numeric questions to calculators
    grading: GradingMode = "three_way"   # CRAG paper: correct / ambiguous / incorrect
    use_refinement: bool = True          # strip irrelevant sentences from kept chunks
    web: WebMode = "trusted"             # fallback restricted to filings/IR (+news)
    verify_numbers: bool = True          # flag numbers in the answer not found in evidence

    recall_k: int = 20                   # candidates per retriever (dense and BM25)
    rerank_pool: int = 24                # fused candidates sent to the cross-encoder
    rerank_top_n: int = 6                # docs sent to the grader
    gen_k: int = 5                       # docs sent to the generator
    min_filtered_hits: int = 3           # below this, relax the period filter
    rerank_skip_below: float = 0.0       # 0 disables; else docs below are 'incorrect' without an LLM call
    web_max_results: int = 5
    max_tickers: int = 3                 # comparison questions


VARIANTS: dict[str, PipelineConfig] = {
    # Hybrid retrieval + rerank + generate. No grading, no filters, no tools.
    "vanilla": PipelineConfig(
        name="vanilla",
        use_query_analysis=False,
        use_metadata_filter=False,
        use_tools=False,
        grading="none",
        use_refinement=False,
        web="off",
        verify_numbers=False,
    ),
    # Approximates the original CRAG---Assistant v1: binary grading, open web fallback.
    "generic_crag": PipelineConfig(
        name="generic_crag",
        use_query_analysis=False,
        use_metadata_filter=False,
        use_tools=False,
        grading="binary",
        use_refinement=False,
        web="open",
        verify_numbers=False,
    ),
    # Full finance-adapted pipeline.
    "fin_crag": PipelineConfig(),
}

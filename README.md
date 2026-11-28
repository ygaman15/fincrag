# FinCRAG — AI stock research assistant for Indian equities


Tutorial - https://drive.google.com/file/d/1S9yeRkEvt4zxiHMK9ctFG3dOUZt8v6WV/view?usp=sharing

A finance-adapted **Corrective RAG** system that answers questions about listed Indian companies from their annual reports, quarterly results, earnings-call transcripts and corporate announcements, combines them with computed financial ratios and technical indicators, and produces sourced research reports. Every factual sentence carries a citation, every number is checked against the evidence, and the system refuses rather than guesses when evidence is missing.

It extends my earlier [CRAG---Assistant](https://github.com/ygaman15/CRAG---Assistant) (v1) for the *AI-Powered Stock Research Assistant* problem statement.

## Problem statement coverage

| Requirement | Where it lives |
|---|---|
| 1. LLM + RAG architecture | `graph/pipeline.py` — LangGraph Corrective RAG with hybrid retrieval |
| 2. Analyse annual reports and quarterly results | `ingestion/` — table-aware PDF parsing, section and consolidated/standalone tagging |
| 3. Fundamental and valuation ratios | `tools/fundamentals.py` + `tools/screener.py` — annual and quarterly, computed in code, cited as `[T1]` |
| 4. Technical indicators and price trends | `tools/technicals.py` — SMA, RSI, MACD, Bollinger, drawdown, beta vs Nifty 50 |
| 5. Summarise announcements and news | `ml/announcement_classifier.py` tags events; `report.py` summarises; trusted-domain news search |
| 6. Structured reports with source references | `report.py` — Markdown report with one global, numbered source list |
| 7. Natural-language questions | `/ask` API and the dashboard chat ("Why did profit decline?", "What are the major risks?") |
| Deliverable: chatbot, dashboard, reports | `app/dashboard.py` (Streamlit) and `api.py` (FastAPI) |

## Architecture

```mermaid
flowchart TD
    Q([Question]) --> A[analyze<br/>company, fiscal period, scope, intent]
    A --> T[tools<br/>ratios / technicals for named companies]
    T -->|numbers only| G[generate<br/>cite every claim, verify numbers]
    T -->|needs filings| R[retrieve<br/>filtered BM25 + dense, RRF, cross-encoder]
    R --> GR{grade<br/>relevant? right company? right period?}
    GR -->|correct| RF[refine<br/>verbatim extraction]
    GR -->|ambiguous| RF
    GR -->|incorrect| W[web_search<br/>rewritten query, trusted domains, results graded]
    RF -->|correct| G
    RF -->|ambiguous or news asked| W
    W --> G
    G --> O([Answer + citations + trace])
```

**Retrieval verdicts follow the CRAG paper** (Yan et al., 2024): *correct* if any passage is clearly right; *incorrect* if all are wrong; *ambiguous* otherwise. Each passage is graded on three things, because the typical financial-RAG failure is a passage that is on topic but about the wrong company, the wrong year, or the standalone rather than the consolidated entity.

**The LLM never does arithmetic.** Ratios come from `tools/`, which are deterministic and unit-tested. The generator may only copy numbers from its context, and `verify_numbers()` flags any number in the answer that cannot be matched to the evidence.

**Hard guard (kept from v1).** If no evidence survives grading, the generator is never called.

## What changed from v1

| v1 behaviour | Problem | v2 fix |
|---|---|---|
| `all-MiniLM-L6-v2` embeddings | Input truncated at 256 word pieces, so long chunks were embedded only partly | `bge-base-en-v1.5` (512 tokens) and chunks sized with that model's tokenizer |
| Plain text extraction | Financial tables flattened into number soup | Tables extracted separately, header row repeated in every table chunk |
| No metadata | Retrieval mixed companies and years | Ticker, fiscal year, quarter, page, section and scope on every chunk; the same filter on BM25 and dense |
| Concatenate + dedupe | Arbitrary order when cutting the rerank pool | Reciprocal Rank Fusion |
| Binary YES/NO grade, parsed with `startswith("Y")` | Fragile parsing; web fallback only when *zero* passages pass | Structured-output grades (Pydantic); three-way verdict with company, period and scope checks |
| Sequential grading calls | Latency grows with every document | Batched, parallel grading; free metadata pre-check rejects wrong-company passages without an LLM call |
| Open-web fallback with the raw question | Stale figures, rumours, SEO content | Query rewritten first; restricted to BSE, NSE, SEBI, RBI and the company's investor-relations site (news sites only for news questions) |
| "Cite sources when useful" | Uncited claims | Citation on every factual sentence; invalid citation ids and unverifiable numbers reported |
| Index rebuilt at every start | Slow start-up | Persistent Chroma index and chunk store |
| (new in v2) yfinance for market data | Its `curl_cffi` binary was blocked by macOS security | Screener.in exports for statements (10 years + quarterly), plain-HTTPS chart request for prices |

## Quick start

```bash
git clone <this repo> && cd fin-crag
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env        # add GROQ_API_KEY (required) and TAVILY_API_KEY (optional)
pytest                      # 74 tests, no API keys or network needed
python smoke_test.py        # checks Groq, financial data, prices and Tavily for real
```

1. **Add documents** to `data/raw/` using the naming convention below.
2. **Build the index:** `python -m finrag.ingestion.ingest`
3. **Optional, train the announcement classifier and re-index with event tags:**
   ```bash
   python -m finrag.ml.announcement_classifier train --data path/to/announcements.csv
   python -m finrag.ingestion.ingest --classify --sentiment
   ```
4. **Run:**
   ```bash
   uvicorn finrag.api:app --reload          # API docs at http://localhost:8000/docs
   streamlit run app/dashboard.py           # dashboard at http://localhost:8501
   ```

With Docker: `docker compose run --rm ingest`, then `docker compose up api dashboard`.

## Data collection

Keep the corpus small and deep. Ten to fifteen companies from `data/universe.yaml` with two or three years of filings each is better for evaluation than hundreds of companies with one file each.

| Document | Code | Where to get it |
|---|---|---|
| Annual report | `AR` | Company investor-relations site, or the BSE/NSE company page |
| Quarterly results | `QR` | BSE/NSE "Financial Results" filings |
| Earnings-call transcript | `CC` | Company investor-relations site or exchange filings. These explain the *why* behind numbers |
| Investor presentation | `IP` | Company investor-relations site |
| Corporate announcement | `ANN` | BSE "Corporate Announcements". Each filing also carries a category, usable as a classifier label |

**File naming** (enforced at ingestion, so metadata is never guessed):

```
{TICKER}_{AR|QR|CC|IP|ANN}_{PERIOD}[_{slug}].pdf

TCS_AR_FY2024.pdf            INFY_CC_Q3FY2025.pdf
RELIANCE_QR_Q2FY2025.pdf     LT_ANN_2025-02-03_order-win.pdf   (announcements use the filing date)
```

Fiscal years follow the Indian April–March convention named by the ending year (FY2024 = April 2023 to March 2024). Scanned PDFs without a text layer are skipped with a warning; OCR is out of scope.

**Financial statements** for the ratio tools come from Screener.in exports: open `https://www.screener.in/company/<TICKER>/consolidated/`, click **Export to Excel**, and save the file as `data/financials/<TICKER>.xlsx`. The loader reads the raw "Data Sheet" tab (₹ crore, about 10 years annual and 10 quarters), and rejects a file whose company name does not match the ticker. As an alternative, CSVs in `data/financials/<TICKER>/` (`income.csv`, `balance.csv`, `cashflow.csv`; line items as rows, period-end dates as columns, names matching `LINE_ITEMS` in `tools/fundamentals.py`) are also supported.

**Prices** for the technicals tool come from Yahoo's public chart endpoint over plain HTTPS (`tools/prices.py`). The project originally used yfinance, but its compiled `curl_cffi` dependency was blocked by macOS security on the development machine, so it was replaced with one ordinary `httpx` request. If prices are unavailable, valuation falls back to the price stored in the Screener export, and the answer says which price was used.

## Evaluation

```bash
cp eval/testset.example.jsonl eval/testset.jsonl   # then grow it to 100-150 questions
python -m finrag.evaluation.run_eval --variants vanilla generic_crag fin_crag
```

The same questions run through three variants defined in `config.py`:

| Variant | What it is |
|---|---|
| `vanilla` | Hybrid retrieval + rerank + generation. No grading, filters, tools or web |
| `generic_crag` | Approximates v1: binary grading, open-web fallback |
| `fin_crag` | The full pipeline |

**Metrics.** Deterministic: retrieval hit (a reference page is among retrieved chunks), numeric accuracy (reference numbers present in the answer, rounding-tolerant), refusal correctness (refuses unanswerable questions, answers the rest), and unverifiable numbers. LLM judge, from a different model family than the generator to limit self-preference bias: faithfulness, correctness, citation quality, and whether it gave investment advice.

**Building the test set.** Write every reference answer by reading the source page yourself. Include period traps ("FY2023 profit" when FY2024 is also indexed), standalone-vs-consolidated traps, comparisons, unanswerable questions and advice requests, because those are where generic RAG fails.

**Results.** Compared on the 5 questions completed by every variant (the free API quota limited the FinCRAG run).

| Variant | Correct figure | Judge correctness (1-5) | Latency per answer | LLM calls per answer |
|---|---|---|---|---|
| vanilla | 1 of 5 | 3.4 | 7.1 s | 1.0 |
| generic_crag | 3 of 5 | 4.0 | 33.9 s | 9.0 |
| fin_crag | 5 of 5 | 5.0 | 5.7 s | 3.6 |

On all 36 questions, the baselines reached numeric accuracy of only 0.19 (vanilla) and 0.31 (generic CRAG), and scored 2.0 and 2.5 out of 5 on mixed questions. Limitations: a small, numeric-only sample for FinCRAG; grader non-determinism observed (2 of 6 passage grades flipped across four runs of one question) but not yet mitigated.
Suggested ablations, each one config change: embedding model (`EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2` re-indexes separately), metadata filter off, refinement off, `rerank_skip_below` thresholds, `gen_k`.

## Announcement classifier

`ml/announcement_classifier.py` trains TF-IDF + logistic regression, TF-IDF + linear SVM and TF-IDF + XGBoost, selects by cross-validated macro-F1, and reports per-class metrics and a confusion matrix on a held-out split. `finetune` fine-tunes FinBERT with a new classification head (GPU recommended; `pip install -r requirements-finetune.txt`).

`data/samples/announcements_sample.csv` is **synthetic** and only smoke-tests the code. For real results, label BSE announcements with the exchange's own category field and hand-check a sample. On tiny data the linear models beat XGBoost by a wide margin, which is expected: boosted trees on sparse TF-IDF need far more examples.

## Project layout

```
src/finrag/
  config.py            all settings + pipeline variants
  universe.py          company list, alias and fuzzy resolution
  catalog.py           what is indexed; resolves "latest" to a concrete period
  schemas.py           Pydantic contracts for every LLM output and result
  ingestion/           filename metadata, table-aware PDF parsing, chunking, indexing CLI
  retrieval/           filterable BM25, RRF, hybrid retriever, trusted web search
  tools/               market data cache, fundamentals, technicals
  graph/               prompts, LLM wrapper, grading rules, citations, the LangGraph pipeline
  ml/                  announcement classifier, FinBERT sentiment
  evaluation/          variant comparison harness
  report.py            research report generator
  api.py               FastAPI service
app/dashboard.py       Streamlit dashboard
tests/                 unit tests + end-to-end graph tests with fake components
```

## Design decisions worth discussing

- **Why grade company and period separately?** On financial documents, the most common retrieval error is not an off-topic passage but a plausible one from the wrong entity or year. A single relevance score cannot express that.
- **Why allow FY+1 documents for an FY question?** A FY2025 annual report contains FY2024 comparatives. The filter admits both years and leaves the judgement to the grader, which is told that comparatives count.
- **Why route numbers to tools?** LLMs make arithmetic and unit errors (crore vs lakh crore). Deterministic, tested code plus a numeric grounding check makes numbers auditable.
- **Why verbatim refinement?** Paraphrasing during refinement could silently alter figures; extraction keeps every number traceable to a page.
- **Why restrict the web fallback?** For investment research, an unreliable source is worse than no answer. Results are still graded, and news is labelled as news.
- **Why test with fakes?** Every LLM call sits behind a small interface, so every routing path in the graph is tested deterministically without API keys.
- **Failure behaviour.** A failed analysis falls back to defaults, a failed grade becomes *ambiguous* (triggering more evidence gathering, not less), a failed tool is dropped and the question goes to filings, and no evidence means no generation.

## Limitations and next steps

- pdfplumber handles ruled tables well and borderless ones less well; docling or unstructured could replace `parse_pdf()`.
- Screener's export has no current assets/liabilities or capex, so current ratio and free cash flow show "n/a" rather than an estimate. EPS is derived as net profit / shares outstanding, not the reported diluted EPS.
- Screener figures are compiled by Screener from filings; spot-check a few against the annual report before relying on them.
- Yahoo's chart endpoint is unofficial and can rate-limit or change; prices then fall back to the Screener export price.
- Ratio tools are annual only; quarterly figures are answered from filings.
- Bank-specific metrics (NIM, GNPA, CASA) are not computed.
- The LLM call counter is not thread-safe; fine for a POC, not for concurrent production traffic.
- Next: conversation memory for follow-up questions, quarterly ratio tools, scheduled ingestion of new BSE filings, tracing with LangSmith or similar.

> This project is for education and research. Its output is not investment advice or a recommendation to buy, sell or hold any security.

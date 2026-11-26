"""
Context assembly, citation parsing and the numeric grounding check (pure, unit-tested).

verify_numbers() is a cheap hallucination guard: every number in the answer
must appear in the evidence the generator saw (allowing for rounding). Numbers
that cannot be matched are surfaced to the user as "could not verify" rather
than silently trusted. Unit conversions (crore vs lakh crore) will be flagged
too; that is a deliberate false-positive-over-false-negative trade-off.
"""
from __future__ import annotations

import re
from typing import Iterable

from langchain_core.documents import Document

from ..schemas import Citation, ToolResult

_CITE_RE = re.compile(r"\[\s*((?:T?\d+)(?:\s*,\s*T?\d+)*)\s*\]")
_NUM_RE = re.compile(r"(?<![A-Za-z0-9.])[-−]?\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|(?<![A-Za-z0-9.,])[-−]?\d+(?:\.\d+)?(?![A-WYZa-wyz0-9])")  # trailing x allowed: 18.5x
_REFUSAL_RE = re.compile(
    r"(don't|do not|cannot|can't|could not|couldn't|unable to) (know|find|answer|determine|locate)"
    r"|not (available|found|provided|mentioned|disclosed) in the (provided |available )?(context|documents|sources)"
    r"|insufficient (information|context|evidence)",
    re.I,
)


def citation_for_doc(i: int, d: Document) -> Citation:
    m = d.metadata
    if m.get("source_type", "").startswith("web"):
        return Citation(
            id=str(i),
            label=f"{m.get('title', 'Web')} ({m.get('url', '')})",
            source_type=m["source_type"],
            url=m.get("url", ""),
        )
    printed = m.get("printed_page") or 0
    page = f"p.{printed} (PDF p.{m.get('page', '?')})" if printed else f"p.{m.get('page', '?')}"
    label = f"{m.get('company', m.get('ticker', ''))} — {m.get('doc_name', '')}, {page}"
    if m.get("section"):
        label += f" ({m['section']})"
    return Citation(
        id=str(i),
        label=label,
        source_type="filing",
        ticker=m.get("ticker", ""),
        doc_name=m.get("doc_name", ""),
        page=m.get("page"),
    )


def build_context(docs: list[Document], tools: list[ToolResult]) -> tuple[str, dict[str, Citation]]:
    blocks, cmap = [], {}
    for t in tools:
        cmap[t.id] = Citation(id=t.id, label=f"{t.title} — {t.source}", source_type="tool", ticker=t.ticker)
        blocks.append(f"[{t.id}] TOOL RESULT ({t.source})\n{t.content}")
    for i, d in enumerate(docs, start=1):
        c = citation_for_doc(i, d)
        cmap[c.id] = c
        scope = d.metadata.get("scope")
        scope_note = f", {scope} statements" if scope in ("consolidated", "standalone") else ""
        tags = "".join(
            f", {k.replace('_', ' ')}: {d.metadata[k]}" for k in ("event_type", "sentiment") if d.metadata.get(k)
        )
        tier = d.metadata.get("source_type", "filing")
        blocks.append(f"[{i}] SOURCE ({tier}: {c.label}{scope_note}{tags})\n{d.page_content}")
    return "\n\n".join(blocks), cmap


_LENTICULAR_RE = re.compile(r"【([^】]*)】")


def normalize_citations(answer: str) -> str:
    """gpt-oss models cite as 【1】 or 【1†L3】 instead of [1]; convert so citations are parsed."""

    def fix(m: re.Match) -> str:
        ids = re.findall(r"T?\d+", m.group(1).split("†")[0])
        return "[" + ", ".join(ids) + "]" if ids else ""

    return _LENTICULAR_RE.sub(fix, answer)


def extract_cited_ids(answer: str) -> list[str]:
    ids: list[str] = []
    for group in _CITE_RE.findall(answer):
        for part in group.split(","):
            p = part.strip()
            if p and p not in ids:
                ids.append(p)
    return ids


def _to_float(token: str) -> float | None:
    try:
        return float(token.replace(",", "").replace("−", "-"))
    except ValueError:
        return None


_PERIOD_RE = re.compile(
    r"\b(?:Q[1-4]\s*)?FY\s*'?\d{2,4}(?:\s*[-–/]\s*\d{2,4})?"   # FY25, FY 2025-26, Q2 FY27
    r"|\b(?:19|20)\d{2}\s*[-–/]\s*\d{2}(?:\d{2})?\b",            # 2024-25, 2025/2026
    re.IGNORECASE,
)


def _numbers(text: str) -> list[tuple[str, float]]:
    out = []
    text = re.sub(r"\bp\.(?=\d)", "p. ", _CITE_RE.sub(" ", text))  # "p.93" -> "p. 93": page refs count as evidence
    text = _PERIOD_RE.sub(" ", text)  # "FY 2025-26", "Q2 FY27", "2024-25" are periods, not figures
    for tok in _NUM_RE.findall(text):
        v = _to_float(tok)
        if v is not None:
            out.append((tok, v))
    return out


def _is_trivial(token: str, value: float) -> bool:
    if "." not in token and "," not in token:
        if abs(value) <= 10:
            return True                      # counts, quarters, list numbers
        if 1990 <= value <= 2100:
            return True                      # years
    return False


def _matches(a: float, token: str, evidence: Iterable[float]) -> bool:
    decimals = len(token.split(".")[1]) if "." in token else 0
    for e in evidence:
        if round(e, decimals) == round(a, decimals) or round(abs(e), decimals) == round(abs(a), decimals):
            return True
        if e and abs(abs(a) - abs(e)) / abs(e) < 0.005:
            return True
    return False


def verify_numbers(answer: str, evidence_texts: Iterable[str]) -> list[str]:
    evidence = [v for t in evidence_texts for _, v in _numbers(t)]
    unverified = []
    for token, value in _numbers(answer):
        if _is_trivial(token, value):
            continue
        if not _matches(value, token, evidence) and token not in unverified:
            unverified.append(token)
    return unverified


def is_refusal(answer: str) -> bool:
    return bool(_REFUSAL_RE.search(answer))

"""
Catalog of what is indexed: ticker -> doc_type -> list of (fiscal_year, quarter).

Used to resolve "latest results" to a concrete period before retrieval, and to
tell the user what data exists when a question cannot be answered.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

Catalog = dict[str, dict[str, list[list]]]


def build_catalog(metadatas: Iterable[dict]) -> Catalog:
    seen: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for m in metadatas:
        seen[m["ticker"]][m["doc_type"]].add((int(m["fiscal_year"]), int(m["fiscal_quarter"]), m["doc_name"]))
    return {
        t: {dt: sorted([list(x) for x in periods]) for dt, periods in types.items()}
        for t, types in seen.items()
    }


def save_catalog(catalog: Catalog, path: Path) -> None:
    path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")


def load_catalog(path: Path) -> Catalog:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def latest_period(
    catalog: Catalog, ticker: str, doc_types: Iterable[str] | None = None
) -> tuple[int, int] | None:
    """Most recent (fiscal_year, quarter) available for a ticker."""
    types = catalog.get(ticker, {})
    wanted = list(doc_types) if doc_types else list(types)
    periods = [
        (fy, q if q else 5)  # a full year (q=0) sorts after Q4 of the same FY
        for dt in wanted
        for fy, q, _ in types.get(dt, [])
        if dt != "announcement"
    ]
    if not periods:
        return None
    fy, q = max(periods)
    return fy, (0 if q == 5 else q)


def describe(catalog: Catalog, ticker: str) -> str:
    types = catalog.get(ticker)
    if not types:
        return f"No documents are indexed for {ticker}."
    parts = []
    for dt, periods in types.items():
        names = sorted({p[2] for p in periods})
        parts.append(f"{dt}: {len(names)} file(s)")
    return f"Indexed for {ticker}: " + "; ".join(parts)

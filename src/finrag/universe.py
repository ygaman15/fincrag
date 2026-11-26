"""
Company universe: deterministic company resolution.

The LLM query analyzer extracts company *mentions*; this module maps them to
tickers. Resolution is deliberately rule-based (alias match + fuzzy fallback)
because a wrong ticker silently poisons every later step.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

from .config import UNIVERSE_PATH


@dataclass(frozen=True)
class Company:
    ticker: str
    yf_symbol: str
    name: str
    sector: str = ""
    aliases: tuple[str, ...] = ()
    ir_domain: str | None = None
    financial: bool = False


def _alias_pattern(alias: str) -> re.Pattern:
    # Custom boundaries so aliases like "L&T" work (\b fails around '&').
    flags = 0 if len(alias) <= 3 else re.IGNORECASE
    return re.compile(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", flags)


class Universe:
    def __init__(self, companies: list[Company]):
        self._by_ticker = {c.ticker: c for c in companies}
        pairs: list[tuple[str, str]] = []
        for c in companies:
            for a in {c.ticker, c.name, *c.aliases}:
                pairs.append((a, c.ticker))
        # Longest aliases first so "HDFC Bank" wins over a shorter overlapping alias.
        pairs.sort(key=lambda p: len(p[0]), reverse=True)
        self._patterns = [(_alias_pattern(a), t) for a, t in pairs]
        self._lookup = {a.lower(): t for a, t in pairs}

    @classmethod
    def load(cls, path: Path | str = UNIVERSE_PATH) -> "Universe":
        import yaml

        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        companies = [
            Company(
                ticker=str(c["ticker"]).upper(),
                yf_symbol=c["yf_symbol"],
                name=c["name"],
                sector=c.get("sector", ""),
                aliases=tuple(c.get("aliases", [])),
                ir_domain=c.get("ir_domain"),
                financial=bool(c.get("financial", False)),
            )
            for c in raw.get("companies", [])
        ]
        return cls(companies)

    def get(self, ticker: str) -> Company | None:
        return self._by_ticker.get(ticker.upper())

    def all(self) -> list[Company]:
        return list(self._by_ticker.values())

    def find_in_text(self, text: str) -> list[str]:
        """Tickers mentioned in free text, in order of first appearance."""
        hits: dict[str, int] = {}
        taken: list[tuple[int, int]] = []
        for pattern, ticker in self._patterns:
            for m in pattern.finditer(text):
                span = m.span()
                if any(s < span[1] and span[0] < e for s, e in taken):
                    continue  # overlaps a longer alias already matched
                taken.append(span)
                hits.setdefault(ticker, span[0])
                hits[ticker] = min(hits[ticker], span[0])
        return [t for t, _ in sorted(hits.items(), key=lambda kv: kv[1])]

    def resolve(self, mention: str) -> str | None:
        """Map one company mention to a ticker: exact alias, then fuzzy match."""
        key = mention.strip().lower()
        if not key:
            return None
        if key in self._lookup:
            return self._lookup[key]
        found = self.find_in_text(mention)
        if found:
            return found[0]
        close = difflib.get_close_matches(key, list(self._lookup), n=1, cutoff=0.85)
        return self._lookup[close[0]] if close else None

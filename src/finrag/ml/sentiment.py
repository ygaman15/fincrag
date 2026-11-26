"""Pre-trained FinBERT sentiment (positive / negative / neutral) for announcements and news."""
from __future__ import annotations

from ..config import DEVICE, SENTIMENT_MODEL


class FinSentiment:
    def __init__(self, model: str = SENTIMENT_MODEL):
        from transformers import pipeline

        self._pipe = pipeline(
            "text-classification",
            model=model,
            truncation=True,
            max_length=512,
            device=0 if DEVICE == "cuda" else -1,
        )

    def predict(self, texts: list[str]) -> list[dict]:
        """[{'label': 'positive', 'score': 0.93}, ...]"""
        return [{"label": r["label"].lower(), "score": round(float(r["score"]), 3)} for r in self._pipe(texts)]

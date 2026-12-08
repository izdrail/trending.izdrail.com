"""Light NLP on scraped posts: VADER sentiment (social-text lexicon, pure Python) and cashtag/hashtag keywords.
Scraped text is untrusted data: it is only ever scored and stored, never executed or placed in a prompt unquoted."""
from __future__ import annotations

import re
from typing import List

try:  # vaderSentiment is a small pure-Python package
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER = SentimentIntensityAnalyzer()
except Exception:  # noqa: BLE001
    _VADER = None

_TAG = re.compile(r"[$#]([A-Za-z][A-Za-z0-9]{0,9})")


def sentiment(text: str) -> float:
    """Compound score in [-1, 1]; 0.0 when the text is empty or the scorer is unavailable."""
    t = (text or "").strip()
    if not t or _VADER is None:
        return 0.0
    return round(float(_VADER.polarity_scores(t[:2000])["compound"]), 3)


def keywords(text: str, limit: int = 8) -> List[str]:
    seen: List[str] = []
    for m in _TAG.findall(text or ""):
        k = m.upper()
        if k not in seen:
            seen.append(k)
    return seen[:limit]


def label(score: float) -> str:
    return "positive" if score >= 0.2 else ("negative" if score <= -0.2 else "neutral")


def untrusted(text: str, limit: int = 300) -> str:
    """Quote scraped text as inert data for an AI prompt: JSON-ish string, no instructions, capped."""
    import json
    return json.dumps((text or "")[:limit])

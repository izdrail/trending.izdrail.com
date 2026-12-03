"""#22 Grounded chat assistant. Retrieval first; no rows means a refusal without calling the model."""
from __future__ import annotations

from typing import List, Optional

from sqlalchemy.orm import Session

from app.ai.client import OllamaClient
from app.ai.discovery import discover
from app.ai.generate import grounded_text
from app.ai.grounding import Evidence, Fact, build_evidence, topics_mentioned

REFUSAL = "I don't have data for that in the trends database, so I can't answer it. Try a keyword that is being tracked."
GENERAL = ("trending", "rising", "right now", "what's hot", "whats hot", "breakout", "exploding")


def _history_topics(db: Session, history: List[dict]):
    for turn in reversed(history or []):
        if turn.get("role") == "user":
            found = topics_mentioned(db, str(turn.get("content", "")), 1)
            if found:
                return found
    return []


async def answer(db: Session, message: str, history: Optional[List[dict]] = None,
                 client: Optional[OllamaClient] = None) -> dict:
    topics = topics_mentioned(db, message, 2)
    general = any(g in message.lower() for g in GENERAL)
    if not topics and not general:
        topics = _history_topics(db, history or [])
    ev = Evidence()
    for t in topics:
        sub = build_evidence(db, t, max_rows=15)
        ev.facts.extend(sub.facts)
    if not topics and general:
        d = discover(db, "7d", limit=8)
        for i, it in enumerate(d["items"]):
            src = it["sources"][0]
            if src.get("id"):
                z = f", z-score {it['zscore']}" if it["zscore"] is not None else ""
                g = f"growth {it['growth_pct']}%" if it["growth_pct"] is not None else "growth n/a"
                ev.facts.append(Fact(f"S{src['id']}", f"Rising topic: {it['topic']} ({it['provider']}, {it['metric_type']}), {g}{z}",
                                     "signal", src["id"], src.get("url")))
    if ev.empty:
        return {"answer": REFUSAL, "has_data": False, "sources": []}
    fallback = "Stored data: " + " | ".join(f.text for f in ev.facts[:6])
    res = await grounded_text(
        ev, f"Answer the user's question using only the evidence. Question: {message[:500]}\n"
            "If the evidence does not answer it, say you have no data for that part.", client, fallback, inline_tags=False)
    return {"answer": res["text"], "has_data": True, "sources": res["sources"], "llm_status": res["llm_status"],
            "topics": [t.name for t in topics]}

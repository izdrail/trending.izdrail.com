"""Daily AI briefing (#82): one grounded summary of what is moving, generated on a schedule on local Ollama,
cached in ai_insights (kind="briefing") with the shared TTL, and served to the dashboard with its generation time.
Every number the model can use comes from the evidence lines; on any model failure a deterministic summary
built from the same rows is stored instead, with llm_status saying what happened."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy.orm import Session

from app.ai.analysis import analyze
from app.ai.client import OllamaClient
from app.ai.generate import cache_get, cache_put, grounded_text
from app.ai.grounding import Evidence, Fact
from app.core.logging import logger
from app.db.models import AIInsight
from app.services import trends_query as tq

KIND = "briefing"
NO_DATA = "No data has been collected yet, so there is nothing to brief."


def _evidence(trending: List[dict], rising: List[dict]) -> Evidence:
    facts: List[Fact] = []
    for i, it in enumerate(trending[:8], 1):
        g = it.get("growth_pct")
        text = (f"{it['topic']}: composite score {it['score']} across {len(it['providers'])} providers")
        if g is not None:
            text += f", growth {g:+}% over the period"
        if it.get("anomaly"):
            text += ", unusual spike against its baseline"
        facts.append(Fact(tag=f"S{i}", text=text, type="signal", id=i))
    for j, it in enumerate(rising[:5], 1):
        g = it.get("growth_pct")
        text = f"{it['topic']} is rising"
        if g is not None:
            text += f", growth {g:+}% over the period"
        facts.append(Fact(tag=f"T{j}", text=text, type="signal", id=100 + j))
    return Evidence(facts=facts, range="7d")


def _fallback(trending: List[dict], rising: List[dict]) -> str:
    top = ", ".join(i["topic"] for i in trending[:3])
    up = ", ".join(f"{i['topic']} ({i['growth_pct']:+}%)" for i in rising[:3] if i.get("growth_pct") is not None)
    out = f"Computed from stored signals. Leading today: {top}."
    if up:
        out += f" Fastest risers: {up}."
    return out


async def generate_daily(db: Session, client: Optional[OllamaClient] = None, now: Optional[datetime] = None,
                         top_n: int = 8) -> dict:
    now = now or datetime.utcnow()
    subject = f"daily:{now:%Y-%m-%d}"
    hit = cache_get(db, KIND, subject)
    if hit:
        return hit
    trending = tq.ranked_topics(db, "7d", None, None, "trending", top_n)
    rising = tq.ranked_topics(db, "7d", None, None, "rising", 5)
    if not trending:
        payload = {"date": f"{now:%Y-%m-%d}", "text": NO_DATA, "topics": [], "rising": [], "llm_status": "no_data"}
        cache_put(db, KIND, subject, payload, "deterministic")
        return payload
    ev = _evidence(trending, rising)
    res = await grounded_text(ev,
                              "Write a daily trends briefing: 3 to 5 sentences on what is leading today, "
                              "what is rising fastest, and any unusual spikes. Use only the evidence.",
                              client, _fallback(trending, rising), num_predict=600, inline_tags=False)
    payload = {
        "date": f"{now:%Y-%m-%d}",
        "text": res["text"],
        "llm_status": res["llm_status"],
        "topics": [{"topic": i["topic"], "slug": i["slug"], "score": i["score"],
                    "growth_pct": i["growth_pct"], "anomaly": i["anomaly"]} for i in trending[:top_n]],
        "rising": [{"topic": i["topic"], "slug": i["slug"], "growth_pct": i["growth_pct"]} for i in rising[:5]],
        "sources": res["sources"],
    }
    cache_put(db, KIND, subject, payload,
              (client.model if client else "default") if res["llm_status"] == "ok" else "deterministic")
    return payload


async def prewarm_analyses(db: Session, n: int = 5, client: Optional[OllamaClient] = None) -> int:
    """Pre-generate per-topic explanations for the fastest risers, so the dashboard is instant later."""
    done = 0
    for it in tq.ranked_topics(db, "7d", None, None, "rising", n):
        try:
            await analyze(db, it["topic"], "30d", client=client)
            done += 1
        except Exception:
            logger.warning("prewarm failed for %s", it["slug"])
    return done


def latest_briefing(db: Session) -> Optional[dict]:
    row = (db.query(AIInsight).filter(AIInsight.kind == KIND)
           .order_by(AIInsight.created_at.desc()).first())
    if row is None:
        return None
    return {**row.payload, "generated_at": row.created_at.isoformat() + "Z"}

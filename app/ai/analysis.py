"""#20 Trend analysis. Stats are computed from rows; the model only words them. Opportunities are not predictions."""
from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from app.ai.client import OllamaClient
from app.ai.generate import cache_get, cache_put, grounded_list, grounded_text
from app.ai.grounding import build_evidence, find_topic

NO_DATA = "No stored data for this keyword yet, so there is nothing to analyse. It is not being tracked, or no provider has collected it."
DISCLAIMER = "Opportunities are suggestions from the stored data, not predictions."


def _fallback_summary(ev) -> str:
    lines = [f.text for f in ev.facts if f.type == "signal"][:6]
    return "Computed from stored signals: " + " | ".join(lines) if lines else "Only news and questions are stored for this topic; no signal metrics yet."


async def analyze(db: Session, keyword: str, range_: str = "30d", client: Optional[OllamaClient] = None,
                  refresh: bool = False) -> dict:
    topic = find_topic(db, keyword)
    if topic is None:
        return {"keyword": keyword, "has_data": False, "message": NO_DATA, "sources": []}
    subject = f"{topic.slug}:{range_}"
    if not refresh:
        hit = cache_get(db, "analysis", subject)
        if hit:
            return hit
    ev = build_evidence(db, topic, range_)
    if ev.empty:
        return {"keyword": keyword, "topic": topic.name, "has_data": False, "message": NO_DATA, "sources": []}
    why = await grounded_text(ev, f"In 3 sentences max, explain why '{topic.name}' is trending using only the evidence: "
                                  "what the numbers show and which news headlines relate. Always call the topic by its name; "
                                  "never call it by a provider or platform name (those are sources, not the topic). "
                                  "If the evidence cannot say why, say so.",
                              client, _fallback_summary(ev), inline_tags=False)
    news = await grounded_text(ev, "Summarise the news headlines in the evidence in 2 sentences. If there are none, say no news is stored.",
                               client, "News headlines: " + "; ".join(f.text for f in ev.facts if f.type == "article")
                               if any(f.type == "article" for f in ev.facts) else "No news stored for this topic.", inline_tags=False)
    aud = await grounded_list(ev, "Name up to 3 likely audiences or industries interested in this topic, each justified by a specific evidence line.", client)
    opp = await grounded_list(ev, "Suggest up to 3 content or product opportunities that follow from the evidence (e.g. a question people ask with no answer). Label each as a suggestion.", client)
    payload = {
        "keyword": keyword, "topic": topic.name, "slug": topic.slug, "range": range_, "has_data": True,
        "why_trending": why["text"], "news_summary": news["text"],
        "audiences": aud["items"], "opportunities": opp["items"], "opportunities_note": DISCLAIMER,
        "stats": [{"text": f.text, "source": {"type": f.type, "id": f.id, "url": f.url}} for f in ev.facts if f.type == "signal"],
        "llm_status": why["llm_status"], "sources": ev.sources(),
    }
    if why["llm_status"] == "ok":
        cache_put(db, "analysis", subject, payload, (client.model if client else "default"))
    return payload

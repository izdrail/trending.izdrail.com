"""Guarded generation: tight prompt with retrieved rows only, citation + number checks, insight cache."""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Any, Callable, Optional

from sqlalchemy.orm import Session

from app.ai.client import AIUnavailable, OllamaClient, get_client
from app.ai.config import ai_settings
from app.ai.grounding import Evidence, cited_tags, strip_tags, ungrounded_numbers
from app.db.models import AIInsight

SYSTEM = (
    "You are a trends analyst. Use ONLY the numbered evidence lines provided. "
    "Never invent numbers, dates, names, causes or sources. If the evidence does not say it, do not say it. "
    "Cite evidence tags like [S12] after each claim. Copy numbers exactly as written. "
    "Do not predict the future; any opportunity is a suggestion, not a forecast. Be brief."
)


def cache_get(db: Session, kind: str, subject: str) -> Optional[dict]:
    row = (db.query(AIInsight).filter(AIInsight.kind == kind, AIInsight.subject == subject,
                                      AIInsight.expires_at > datetime.utcnow())
           .order_by(AIInsight.created_at.desc()).first())
    if row:
        return {**row.payload, "cached": True, "generated_at": row.created_at.isoformat() + "Z"}
    return None


def cache_put(db: Session, kind: str, subject: str, payload: dict, model: str) -> None:
    db.add(AIInsight(kind=kind, subject=subject, payload=payload, source_refs=payload.get("sources"), model=model,
                     expires_at=datetime.utcnow() + timedelta(hours=ai_settings.insight_ttl_hours)))
    db.commit()


_LEAK_RE = re.compile(r"^\s*(we are given|we need to|we are asked|okay,? (let|so|i)|let me|let's|first,? (i|we|the user|let)|the user'?s? (is asking|wants|question|asked|query)|i need to|i should|i'll (start|need)|looking at the evidence|hmm|alright|so,? (the user|i|we))", re.I)


def looks_like_reasoning(text: str) -> bool:
    return bool(_LEAK_RE.search(text or "")) or "<think>" in (text or "").lower()


async def grounded_text(evidence: Evidence, instruction: str, client: Optional[OllamaClient] = None,
                        fallback: Optional[str] = None, num_predict: int = 500, model: Optional[str] = None) -> dict:
    """Returns {text, sources, grounded, llm_status}. Falls back to `fallback` (built from rows) on any failure."""
    client = client or get_client()
    prompt = f"EVIDENCE:\n{evidence.render()}\n\nTASK: {instruction}"
    try:
        raw = await client.chat(SYSTEM, prompt, num_predict=num_predict, **({"model": model} if model else {}))
    except AIUnavailable as e:
        return {"text": fallback, "sources": evidence.sources(), "grounded": True, "llm_status": f"unavailable: {e}"}
    if looks_like_reasoning(raw):
        return {"text": fallback, "sources": evidence.sources(), "grounded": True,
                "llm_status": "rejected: model returned reasoning text instead of an answer"}
    bad = ungrounded_numbers(raw, evidence.render())
    if bad:
        return {"text": fallback, "sources": evidence.sources(), "grounded": True,
                "llm_status": f"rejected: answer contained numbers not in the data ({', '.join(bad)})"}
    tags = cited_tags(raw, evidence)
    return {"text": strip_tags(raw), "sources": evidence.sources(tags or None), "grounded": True, "llm_status": "ok",
            "cited": sorted(tags)}


async def grounded_list(evidence: Evidence, instruction: str, client: Optional[OllamaClient] = None,
                        num_predict: int = 700) -> dict:
    """Model returns {"items":[{"text":..., "based_on":["S1"]}]}; items with bad numbers or no valid citation are dropped."""
    client = client or get_client()
    prompt = (f"EVIDENCE:\n{evidence.render()}\n\nTASK: {instruction}\n"
              'Reply as JSON: {"items":[{"text":"...","based_on":["S12","A3"]}]} where based_on lists evidence tags.')
    try:
        data: Any = await client.chat_json(SYSTEM, prompt, num_predict=num_predict)
    except AIUnavailable as e:
        return {"items": [], "llm_status": f"unavailable: {e}"}
    raw_items = data.get("items") if isinstance(data, dict) else None
    valid = {f.tag: f for f in evidence.facts}
    items, dropped = [], 0
    for it in raw_items or []:
        if not isinstance(it, dict) or not isinstance(it.get("text"), str):
            dropped += 1
            continue
        tags = [t for t in (it.get("based_on") or []) if t in valid]
        if not tags or ungrounded_numbers(it["text"], evidence.render()):
            dropped += 1
            continue
        items.append({"text": strip_tags(it["text"]), "based_on": [{"type": valid[t].type, "id": valid[t].id,
                                                                    "url": valid[t].url} for t in tags]})
    return {"items": items, "llm_status": "ok" if items else "no usable output", "dropped": dropped}

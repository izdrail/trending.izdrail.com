"""AI trend explanations for Instagram (U8). Local Ollama only. The model words stored metrics; it never sees anything else.
Evidence lines carry the metric label (measured / estimate / derived) and source. Refuses with state=insufficient_data
when the series is under the analytics guards, without calling the model. The numbers check from app/ai/grounding.py
rejects any answer containing a figure that is not in the evidence, and a deterministic text built from the same rows
is returned instead. We hold no captions, creators or content for public posts, so the model is told it cannot state causes."""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.ai.client import OllamaClient
from app.ai.generate import cache_get, cache_put, grounded_text
from app.ai.grounding import Evidence, Fact
from app.db.models import AIInsight
from app.services import instagram_api as api

KIND = "ig_explanation"
SECTIONS = ("audio", "hashtags", "topics")
NO_CAUSE = ("Instagram data here has no captions, creators or content for these items, so the evidence cannot say why something is rising. "
            "Describe only what the numbers show and say plainly that the cause is not in the data.")
INSTRUCTION = ("In 3 sentences max, explain the movement shown by the evidence. For each figure say whether it is measured, an estimate "
               "or derived, using the label on its evidence line, and name the source. " + NO_CAUSE)
REFUSAL = {"audio": "Needs at least two rank observations of this sound from the same source.",
           "hashtags": "Needs two weekly snapshots of this hashtag's total.",
           "topics": "Emerging topics need caption terms from the Meta hashtag sample, which is not collected (no credentials configured)."}


def _fmt(v) -> str:
    return f"{v:,.0f}" if isinstance(v, (int, float)) and abs(v) >= 1000 else (f"{v:g}" if isinstance(v, (int, float)) else str(v))


def _metric(facts: List[Fact], grounded: List[Dict], text: str, metric: str, value, type_: str, source: Optional[str]) -> None:
    n = len(facts) + 1
    facts.append(Fact(tag=f"S{n}", text=f"{text} [{type_}, {source}]", type="metric", id=n))
    grounded.append({"metric": metric, "value": value, "type": type_, "source": source})


def audio_evidence(db: Session, key: str, range_: str):
    r = api.audio_detail(db, key, range_)
    if r is None or r["data"]["item"] is None:
        return None, None, "Unknown sound or no observations in range."
    item, rank = r["data"]["item"], r["data"]["series"]["rank"]
    src = item["rank"]["source"]
    pts = [p for p in rank if p["source"] == src]
    if len(pts) < 2:
        return None, None, REFUSAL["audio"]
    facts, grounded = [], []
    name = f"{item['title']}" + (f" by {item['artist']}" if item["artist"] else "")
    _metric(facts, grounded, f"{name}: current position in the trending audio list is {_fmt(pts[-1]['value'])}", "audio_rank", pts[-1]["value"], "measured", src)
    _metric(facts, grounded, f"{name}: position at the first observation in range was {_fmt(pts[0]['value'])} ({len(pts)} observations)", "audio_rank_first", pts[0]["value"], "measured", src)
    mv = item["rank_movement"]
    if mv["type"] == "derived":
        _metric(facts, grounded, f"{name}: places moved up since the previous observation: {_fmt(mv['value'])}", "rank_movement", mv["value"], "derived", src)
    for field, label in (("reels_using", "Reels using the sound"), ("new_24h", "new Reels in 24 hours"),
                         ("top_reel_median_views", "median views of its top Reels"), ("like_rate", "like rate of its top Reels in percent")):
        m = item[field]
        if m["type"] == "estimate":
            _metric(facts, grounded, f"{name}: {label} is {_fmt(m['value'])}", f"audio_{field}", m["value"], "estimate", m["source"])
    return Evidence(facts=facts), grounded, None


def hashtag_evidence(db: Session, name: str, range_: str):
    r = api.hashtag_detail(db, name, "90d")
    if r is None or r["data"]["item"] is None:
        return None, None, "Unknown hashtag."
    item, totals = r["data"]["item"], r["data"]["series"]["total"]
    g = item["weekly_growth"]
    if len(totals) < 2 or g["type"] != "derived":
        return None, None, REFUSAL["hashtags"]
    facts, grounded, tag = [], [], item["hashtag"]
    _metric(facts, grounded, f"{tag}: post total this week is about {_fmt(totals[-1]['value'])} (rounded by the source)", "hashtag_posts_total", totals[-1]["value"], "estimate", "ignix")
    _metric(facts, grounded, f"{tag}: post total the week before was about {_fmt(totals[-2]['value'])}", "hashtag_posts_total_prev", totals[-2]["value"], "estimate", "ignix")
    _metric(facts, grounded, f"{tag}: weekly growth is {g['value']:g}%, a change of {_fmt(g['delta'])} posts", "hashtag_posts_weekly_growth", g["value"], "derived", "ignix")
    _metric(facts, grounded, f"{tag}: the source rounds totals, so the growth figure is {'larger than' if g['reliable'] else 'within'} the rounding error of {_fmt(g['rounding_error'])} posts", "rounding_error", g["rounding_error"], "derived", "ignix")
    if item["category_rank"]["type"] == "measured":
        _metric(facts, grounded, f"{tag}: position in its category list is {_fmt(item['category_rank']['value'])}", "category_rank", item["category_rank"]["value"], "measured", "ignix")
    return Evidence(facts=facts), grounded, None


def _fallback(ev: Evidence) -> str:
    return "Computed from stored metrics: " + " | ".join(f.text for f in ev.facts)


async def explain(db: Session, section: str, key: str, client: Optional[OllamaClient] = None, refresh: bool = False,
                  range_: str = "30d") -> dict:
    base = {"section": section, "key": key, "ai_generated": False}
    if section == "topics":
        return {**base, "state": "insufficient_data", "text": None, "reason": REFUSAL["topics"], "grounded_on": []}
    subject = f"{section}:{key}"
    if not refresh:
        hit = cache_get(db, KIND, subject)
        if hit:
            return hit
    ev, grounded, reason = (audio_evidence if section == "audio" else hashtag_evidence)(db, key, range_)
    if ev is None:
        return {**base, "state": "insufficient_data", "text": None, "reason": reason, "grounded_on": []}
    out = await grounded_text(ev, INSTRUCTION, client, _fallback(ev), inline_tags=False)
    ok = out["llm_status"] == "ok"
    payload = {**base, "state": "ok", "text": out["text"], "ai_generated": ok, "grounded_on": grounded, "llm_status": out["llm_status"],
               "model": (client.model if client else None) if ok else None, "generated_at": datetime.utcnow().replace(microsecond=0).isoformat() + "Z", "cached": False}
    if ok:
        cache_put(db, KIND, subject, payload, payload["model"] or "default")
        row = db.query(AIInsight).filter(AIInsight.kind == KIND, AIInsight.subject == subject).order_by(AIInsight.id.desc()).first()
        payload["id"] = row.id
    return payload


def get_explanation(db: Session, explanation_id: int) -> Optional[dict]:
    row = db.get(AIInsight, explanation_id)
    if not row or row.kind != KIND:
        return None
    return {**row.payload, "id": row.id, "cached": True, "generated_at": row.created_at.isoformat() + "Z"}

"""#21 Content intelligence. Gaps and long-tail come from rows; wording ideas come from the model, grounded and labelled."""
from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from app.ai.client import OllamaClient
from app.ai.discovery import similar
from app.ai.generate import grounded_list
from app.ai.grounding import build_evidence, find_topic
from app.db.models import ArticleRow, QuestionRow

KINDS = {
    "seo_keywords": "List up to 8 SEO keyword ideas for this topic, built from the evidence phrases (headlines, questions, topic name).",
    "long_tail": None,
    "headlines": "Write up to 5 headline ideas for an article on this topic. Each must be supported by an evidence line. No invented statistics.",
    "blog_topics": "Suggest up to 5 blog post topics that answer the questions or follow the news in the evidence.",
    "content_gaps": None,
    "social_ideas": "Suggest up to 4 short social post ideas based on the evidence. No invented statistics or hashtags counts.",
}


def _covered(question: str, titles: list) -> bool:
    return any(similar(question, t, 0.5) for t in titles)


def long_tail(db: Session, topic) -> list:
    qs = db.query(QuestionRow).filter(QuestionRow.topic_id == topic.id).order_by(QuestionRow.captured_at.desc()).limit(50).all()
    seen, out = set(), []
    for q in qs:
        k = q.text.strip().lower()
        if k in seen:
            continue
        seen.add(k)
        out.append({"text": q.text, "based_on": [{"type": "question", "id": q.id, "url": q.source_url}]})
    return out


def content_gaps(db: Session, topic) -> list:
    """Questions people ask that no stored headline for the topic addresses."""
    titles = [a.title for a in db.query(ArticleRow).filter(ArticleRow.topic_id == topic.id).limit(200).all()]
    out = []
    for item in long_tail(db, topic):
        if not _covered(item["text"], titles):
            out.append({"text": f"Unanswered in stored coverage: {item['text']}", "based_on": item["based_on"]})
    return out


async def generate(db: Session, keyword: str, kind: str, client: Optional[OllamaClient] = None) -> dict:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of: {', '.join(sorted(KINDS))}")
    topic = find_topic(db, keyword)
    if topic is None:
        return {"keyword": keyword, "kind": kind, "has_data": False, "items": [], "sources": [],
                "message": "No stored data for this keyword, so no grounded ideas can be made."}
    ev = build_evidence(db, topic)
    if ev.empty:
        return {"keyword": keyword, "kind": kind, "has_data": False, "items": [], "sources": [],
                "message": "No stored data for this keyword, so no grounded ideas can be made."}
    if kind == "long_tail":
        res = {"items": long_tail(db, topic), "llm_status": "not used: taken directly from stored questions"}
    elif kind == "content_gaps":
        res = {"items": content_gaps(db, topic), "llm_status": "not used: stored questions vs stored headlines"}
    else:
        res = await grounded_list(ev, KINDS[kind], client)
    msg = None if res["items"] else "No grounded suggestions could be produced from the stored data."
    return {"keyword": keyword, "topic": topic.name, "kind": kind, "has_data": True, "items": res["items"],
            "label": "Suggestions based on stored data, not forecasts.", "llm_status": res["llm_status"],
            "message": msg, "sources": ev.sources()}

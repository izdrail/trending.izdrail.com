"""Ask: natural-language questions over the stored dataset ("what is trending in gaming today").

Flow: parse the question into (category, window, kind, extras) -> retrieve rows -> build numbered evidence ->
deterministic answer always built from the rows -> local model only rewords it (numbers are checked against the evidence;
any failure returns the deterministic answer). No rows -> refusal without calling the model."""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.ai.config import ai_settings
from app.ai.client import OllamaClient
from app.ai.generate import grounded_text
from app.ai.grounding import Evidence, Fact
from app.core.categories import CATEGORIES
from app.db.models import QuestionRow, SignalRow
from app.services import news as news_svc
from app.services import trends_query as tq

SOCIAL = ("hackernews", "devto", "stackexchange", "lobsters", "producthunt", "mastodon", "bluesky", "reddit", "youtube")
UNCLEAR = ("I couldn't tell what you want to know. Try something like \"what is trending in AI this week\", "
           "\"fastest rising topics this month\" or \"top news in gaming today\".")
INTENT_WORDS = {"trending", "trend", "trends", "popular", "hot", "buzz", "viral", "top", "best", "happening", "talking",
                "discussed", "news", "headlines", "stories", "rising", "growing", "falling", "declining", "emerging",
                "surging", "breakout", "exploding", "fastest", "questions", "asking", "interesting", "new", "latest"}
REFUSAL = ("I don't have collected data matching that yet, so I can't answer it. "
           "Collection may not have run, or nothing is stored for that category and period.")
SYNONYMS = {
    "ai": ("ai", "artificial intelligence", "machine learning", "llm"),
    "technology": ("tech", "technology"),
    "software-development": ("dev", "developer", "developers", "programming", "software", "coding"),
    "finance": ("finance", "crypto", "stocks", "markets", "investing"),
    "entertainment": ("entertainment", "movies", "film", "music", "tv", "celebrity", "celebrities"),
    "gaming": ("gaming", "games", "game", "esports"),
    "sports": ("sports", "sport", "football", "soccer", "nba", "nfl"),
    "politics": ("politics", "political", "election", "elections"),
    "health": ("health", "medical", "medicine"),
    "science": ("science", "space", "research"),
    "business": ("business", "startups", "startup", "economy"),
    "environment": ("environment", "climate"),
    "education": ("education", "school", "learning"),
    "marketing": ("marketing", "seo", "ads", "advertising"),
    "travel": ("travel", "tourism", "flights"),
    "automotive": ("cars", "car", "automotive", "ev", "evs"),
}
WINDOWS = (("today", "24h"), ("tonight", "24h"), ("right now", "24h"), ("last 24", "24h"), ("24h", "24h"),
           ("this week", "7d"), ("past week", "7d"), ("last week", "7d"), ("week", "7d"),
           ("this month", "30d"), ("past month", "30d"), ("last month", "30d"), ("month", "30d"),
           ("quarter", "90d"), ("this year", "12m"), ("past year", "12m"), ("year", "12m"))
RANGE_DAYS = {"24h": 1, "7d": 7, "30d": 30, "90d": 90, "12m": 365}


SUBJECT_RE = re.compile(
    r"\b(?:tell me about|about|regarding|on|for|around|who is|who are|what is|what's|whats|explain)\s+(?:the\s+|a\s+)?(.+?)"
    r"(?:\s+(?:today|tonight|this week|this month|this year|right now|lately|recently|now)\b.*)?[?.!\s]*$", re.I)
GENERIC_SUBJECT = {"trending", "trend", "trends", "popular", "hot", "happening", "new", "rising", "falling", "news", "going on",
                   "up", "everything", "anything", "something", "it", "this", "that", "me", "you", "the news", "latest"}


def extract_subject(db: Session, message: str) -> Optional[str]:
    """A named topic/entity the user asks about: a known topic name in the text, else the phrase after about/on/for/who is."""
    from app.ai.grounding import topics_mentioned
    cat_words = {w for syns in SYNONYMS.values() for w in syns} | set(CATEGORIES) | {l.lower() for l in CATEGORIES.values()}
    # "#technology" is a hashtag topic, but in "trending in technology today?" the user means the category:
    # compare names without the leading '#', so category words are never mistaken for a named subject.
    known = [t for t in topics_mentioned(db, message, 1) if t.name.lower().lstrip("#") not in cat_words]
    if known:
        return known[0].name
    m = SUBJECT_RE.search(message.strip())
    if not m:
        return None
    sub = re.sub(r"^(?:in|the)\s+", "", m.group(1).strip(), flags=re.I).strip(" ?.!\"'")
    if not (2 <= len(sub) <= 60) or sub.lower() in GENERIC_SUBJECT or sub.lower() in cat_words:
        return None
    if sub.lower().split()[0] in INTENT_WORDS:
        return None  # "trending in gaming", "rising topics": a trend question, not a named subject
    return sub


def parse(message: str) -> Dict:
    m = message.lower()
    words = set(re.findall(r"[a-z0-9']+", m))
    category = None
    for slug, label in CATEGORIES.items():
        if re.search(rf"\b{re.escape(slug)}\b", m) or re.search(rf"\b{re.escape(label.lower())}\b", m):
            category = slug
            break
    if not category:
        for slug, syns in SYNONYMS.items():
            if any((s in words) if " " not in s else (s in m) for s in syns):
                category = slug
                break
    range_ = next((r for k, r in WINDOWS if k in m), "7d")
    if any(w in m for w in ("declin", "fall", "drop", "losing", "cooling", "dying")):
        kind = "declining"
    elif any(w in m for w in ("rising", "growing", "breakout", "exploding", "fastest", "surging", "emerging")):
        kind = "rising"
    else:
        kind = "trending"
    understood = bool(category or any(k in m for k, _ in WINDOWS) or words & INTENT_WORDS
                      or any(w in m for w in ("declin", "fall", "drop", "losing", "cooling", "dying", "people ask")))
    return {"understood": understood, "category": category, "range": range_, "kind": kind,
            "want_news": any(w in words for w in ("news", "headlines", "stories", "article", "articles")),
            "want_social": any(w in words for w in ("social", "reddit", "hn", "hackernews", "mastodon", "bluesky", "dev", "discussed", "discussion", "community")),
            "want_questions": "questions" in words or "people ask" in m or "asking" in words}


def retrieve_subject(db: Session, q: Dict, now: datetime) -> Dict[str, list]:
    """Rows about one named topic: its ranked row (if known), news, social mentions and questions that contain it."""
    sub = q["subject"]
    low = sub.lower()
    since = now - timedelta(days=RANGE_DAYS[q["range"]])
    from app.services.topics import normalize_keyword
    slug = normalize_keyword(sub).replace(" ", "-")
    topics = [t for t in tq.ranked_topics(db, q["range"], None, None, "trending", 200, now) if t["slug"] == slug][:1]
    news = news_svc.list_news(db, q=sub, sort="latest", limit=5)
    soc = [r for r in db.query(SignalRow).filter(func.lower(SignalRow.keyword).contains(low), SignalRow.provider.in_(SOCIAL),
                                                 SignalRow.captured_at >= since)
           .order_by(SignalRow.captured_at.desc()).limit(40).all() if r.metric_name != "rank"]
    seen, uniq = set(), []
    for r in sorted(soc, key=lambda r: -(r.value or 0)):
        if r.keyword not in seen:
            seen.add(r.keyword)
            uniq.append(r)
    qs = db.query(QuestionRow).filter(func.lower(QuestionRow.keyword).contains(low)).order_by(QuestionRow.captured_at.desc()).limit(6).all()
    return {"topics": topics, "news": news, "social": uniq[:6], "questions": qs}


def retrieve(db: Session, q: Dict, now: Optional[datetime] = None) -> Dict[str, list]:
    now = now or datetime.utcnow()
    if q.get("subject"):
        return retrieve_subject(db, q, now)
    since = now - timedelta(days=RANGE_DAYS[q["range"]])
    topics = tq.ranked_topics(db, q["range"], None, q["category"], q["kind"], 8, now)
    if not topics and q["kind"] in ("rising", "declining"):
        # Daily history is too short on a young dataset: measure the change on hourly buckets instead.
        topics = tq.ranked_topics(db, q["range"], None, q["category"], q["kind"], 8, now, period="hour")
        if not topics:
            # Still nothing measurable: say so, and show what is prominent instead of a bare refusal.
            q["fallback_from"] = q["kind"]
            topics = tq.ranked_topics(db, q["range"], None, q["category"], "trending", 8, now)
            for t in topics:
                t["growth_pct"] = None
    news = news_svc.list_news(db, category=q["category"], start=since, sort="trending", limit=5)
    sq = db.query(SignalRow).filter(SignalRow.provider.in_(SOCIAL), SignalRow.captured_at >= since)
    if q["category"]:
        sq = sq.filter(SignalRow.category == q["category"])
    social = [r for r in sq.order_by(SignalRow.captured_at.desc(), SignalRow.value.desc()).limit(60).all() if r.metric_name != "rank"]
    seen, uniq = set(), []
    for r in sorted(social, key=lambda r: -(r.value or 0)):
        if r.keyword not in seen:
            seen.add(r.keyword)
            uniq.append(r)
    questions = []
    if q["want_questions"]:
        questions = db.query(QuestionRow).order_by(QuestionRow.captured_at.desc()).limit(8).all()
    return {"topics": topics, "news": news, "social": uniq[:6], "questions": questions}


def _pct(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:+g}%"


def _ordinal(n: int) -> str:
    return {1: "top", 2: "second", 3: "third"}.get(n, "a leading")


def build(q: Dict, rows: Dict[str, list]) -> tuple:
    """Returns (evidence, items, deterministic_text). items are the cited structured rows."""
    ev, items = Evidence(range=q["range"]), []
    lines = []
    for t in rows["topics"]:
        tag = f"T{t['rank']}"
        g = t["growth_pct"]
        mood = "" if g is None else (", rising very fast" if g >= 100 else ", gaining attention" if g > 0 else ", losing attention")
        txt = f"Topic: {t['topic']} (ranked {_ordinal(t['rank'])} by attention, seen on {', '.join(t['providers'])}{mood})"
        ev.facts.append(Fact(tag, txt, "signal", t["rank"], None))
        items.append({"tag": tag, "type": "topic", "title": t["topic"], "metric_type": "derived",
                      "score": t["score"], "growth_pct": t["growth_pct"], "providers": t["providers"], "url": None})
    for n in rows["news"]:
        tag = f"A{n['id']}"
        ev.facts.append(Fact(tag, f"News: \"{n['title']}\" by {n['source'] or 'unknown publisher'}", "article", n["id"], n["url"]))
        items.append({"tag": tag, "type": "news", "title": n["title"], "source": n["source"], "url": n["url"]})
    for r in rows["social"]:
        tag = f"S{r.id}"
        ev.facts.append(Fact(tag, f"{r.provider}: \"{r.keyword}\" (a popular item on {r.provider} right now)", "signal", r.id, r.source_url))
        items.append({"tag": tag, "type": "social", "title": r.keyword, "platform": r.provider, "metric": r.metric_name,
                      "value": r.value, "metric_type": r.metric_type, "url": r.source_url})
    for r in rows["questions"]:
        tag = f"Q{r.id}"
        ev.facts.append(Fact(tag, f"Question people ask: \"{r.text}\"", "question", r.id, r.source_url))
        items.append({"tag": tag, "type": "question", "title": r.text, "url": r.source_url})

    scope = f"{CATEGORIES[q['category']] if q['category'] else 'all categories'}, last {q['range']}"
    if q.get("subject") and rows["topics"]:
        t = rows["topics"][0]
        lines.append(f"{t['topic']}: derived score {t['score']}"
                     + (f", growth {_pct(t['growth_pct'])}" if t["growth_pct"] is not None else "")
                     + f", seen on {', '.join(t['providers'])}.")
    elif rows["topics"]:
        head = {"trending": "Top trending topics", "rising": "Fastest rising topics", "declining": "Fastest declining topics"}[q["kind"]]
        lines.append(f"{head} ({scope}): " + "; ".join(
            f"{t['topic']} (growth {_pct(t['growth_pct'])})" if t["growth_pct"] is not None else t["topic"] for t in rows["topics"][:5]) + ".")
    if rows["news"]:
        lines.append("Top news: " + "; ".join(f"{n['title']} ({n['source']})" if n["source"] else n["title"] for n in rows["news"][:3]) + ".")
    if rows["social"]:
        lines.append("Community: " + "; ".join(f"{r.keyword} ({r.provider})" for r in rows["social"][:3]) + ".")
    if rows["questions"]:
        lines.append("People ask: " + "; ".join(r.text for r in rows["questions"][:3]) + ".")
    return ev, items, " ".join(lines)


async def ask(db: Session, message: str, client: Optional[OllamaClient] = None, now: Optional[datetime] = None) -> dict:
    q = parse(message)
    q["subject"] = extract_subject(db, message)
    if q["subject"]:
        q["understood"] = True
        q["range"] = "30d" if q["range"] == "7d" and not any(k in message.lower() for k, _ in WINDOWS) else q["range"]
    if not q["understood"]:
        return {"interpreted": {"category": None, "range": None, "kind": None}, "answer": UNCLEAR, "has_data": False,
                "items": [], "sources": [], "llm_status": "not_called"}
    rows = retrieve(db, q, now)
    note = None
    if q.get("fallback_from") and rows["topics"]:
        word = "rising" if q["fallback_from"] == "rising" else "declining"
        note = (f"There isn't enough history collected yet to say what is {word}, because that needs a few days of data. "
                "Here is what is most prominent right now instead.")
    ev, items, det = build({**q, "kind": "trending"} if note else q, rows)
    base = {"interpreted": {"category": q["category"], "range": q["range"], "kind": q["kind"],
                            **({"subject": q["subject"]} if q.get("subject") else {})}}
    if ev.empty:
        return {**base, "answer": REFUSAL, "has_data": False, "items": [], "sources": [], "llm_status": "not_called"}
    if note:  # the question's premise (rising/declining) is unmeasured: do not let the model echo it as fact
        return {**base, "answer": f"{note} {det}", "note": note, "has_data": True, "items": items,
                "sources": [], "llm_status": "not_called", "deterministic_answer": det,
                "basis": "stored rows only; scores are derived, not search volumes"}
    res = await grounded_text(
        ev, f"Answer the user's question in at most 4 sentences using only the evidence. Name items by title, never by tag or id. "
            f"Never start a sentence with a label like 'Topic:' or 'Item:'. "
            f"Write in plain, friendly language for a general reader; do not mention scores, rankings numbers or percentages. "
            f"Question: {message[:500]}\n"
            "Answer with what the evidence has. Do not mention missing data, unavailable figures or what you cannot say, "
            "unless the evidence has nothing at all about the question.", client, det,
        model=ai_settings.ask_model, inline_tags=False)
    return {**base, "answer": f"{note} {res['text']}" if note else res["text"], "note": note, "has_data": True, "items": items, "sources": res["sources"],
            "llm_status": res["llm_status"], "deterministic_answer": det,
            "basis": "stored rows only; scores and growth are derived, not search volumes"}

"""AI endpoints (lane E). Read stored rows only; every answer carries sources."""
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.ai import analysis, ask as ask_mod, chat, content, discovery
from app.ai.generate import cache_get, cache_put
from app.db.session import get_db

router = APIRouter(prefix="/api/v2/ai", tags=["ai"])
RANGES = "^(24h|7d|30d|90d|12m)$"


def _env(data, db: Session, **meta):
    from app.services.trends_query import source_meta
    try:
        sources = source_meta(db)
    except Exception:
        sources = []
    return {"data": data, "meta": {"generated_at": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"), "sources": sources, **meta}}


class AnalyzeIn(BaseModel):
    keyword: str = Field(min_length=1, max_length=200)
    range: str = Field("30d", pattern=RANGES)
    refresh: bool = False


class ContentIn(BaseModel):
    keyword: str = Field(min_length=1, max_length=200)
    kind: str


class ChatTurn(BaseModel):
    role: str
    content: str = Field(max_length=2000)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: List[ChatTurn] = Field(default_factory=list, max_length=20)


@router.post("/analyze")
async def analyze(body: AnalyzeIn, db: Session = Depends(get_db)):
    return _env(await analysis.analyze(db, body.keyword, body.range, refresh=body.refresh), db, range=body.range)


@router.post("/content")
async def content_ideas(body: ContentIn, db: Session = Depends(get_db)):
    try:
        data = await content.generate(db, body.keyword, body.kind)
    except ValueError as e:
        raise HTTPException(422, str(e))
    return _env(data, db)


class AskIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)


@router.post("/ask")
async def ask_endpoint(body: AskIn, db: Session = Depends(get_db)):
    return _env(await ask_mod.ask(db, body.message), db)


@router.post("/chat")
async def chat_endpoint(body: ChatIn, db: Session = Depends(get_db)):
    return _env(await chat.answer(db, body.message, [t.model_dump() for t in body.history]), db)


@router.get("/briefing")
def briefing_endpoint(db: Session = Depends(get_db)):
    from app.ai import briefing as briefing_mod
    return _env(briefing_mod.latest_briefing(db), db)


@router.get("/discovery")
def discovery_endpoint(range: str = Query("7d", pattern=RANGES), category: Optional[str] = None,
                       geo: Optional[str] = None, limit: int = Query(10, ge=1, le=50), db: Session = Depends(get_db)):
    subject = f"v2:{range}:{category or ''}:{geo or ''}:{limit}"
    data = cache_get(db, "discovery", subject)
    if data is None:
        data = discovery.discover(db, range, category, geo, limit)
        data["anomalies"] = [d for d in discovery.detect(db, range, category, geo) if d["anomaly"]][:limit]
        if data["items"] or data["anomalies"]:
            cache_put(db, "discovery", subject, data, "deterministic")
    return _env(data, db, range=range, category=category, geo=geo)

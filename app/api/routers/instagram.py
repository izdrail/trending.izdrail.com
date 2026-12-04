"""Instagram intelligence endpoints (U7). Contract: docs/instagram-api-contract.md. Read stored rows only."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.core.categories import CATEGORIES
from app.db.session import get_db
from app.ai import instagram as ai_ig
from app.services import instagram_api as svc

router = APIRouter(prefix="/api/v2/instagram", tags=["instagram"])
RANGE = Query("7d", pattern="^(24h|7d|30d|90d)$")
LIMIT = Query(20, ge=1, le=100)


def _cat(category: Optional[str]):
    if category and category not in CATEGORIES:
        raise HTTPException(status_code=422, detail=f"Unknown category '{category}'")


def _section(section: str):
    if section not in svc.SECTIONS:
        raise HTTPException(status_code=422, detail="section must be audio, hashtags or topics")


@router.get("/status")
def get_status(db: Session = Depends(get_db)):
    return svc.status(db)


@router.get("/overview")
def get_overview(range: str = RANGE, category: Optional[str] = None, db: Session = Depends(get_db)):
    _cat(category)
    parts = {"audio": svc.audio_list(db, range, "rank", 3), "hashtags": svc.hashtags_list(db, range, category, "growth", 3),
             "reels": svc.reels_list(db, range), "topics": svc.topics_list(db, range)}
    sections = {k: {"coverage": v["meta"]["coverage"], "top": v["data"]["items"][:3]} for k, v in parts.items()}
    return svc.envelope({"sections": sections}, range, category)


@router.get("/audio")
def get_audio(range: str = RANGE, sort: str = Query("rank", pattern="^(rank|momentum|new)$"), limit: int = LIMIT,
              q: Optional[str] = None, db: Session = Depends(get_db)):
    return svc.audio_list(db, range, sort, limit, q)


@router.get("/audio/{audio_id}")
def get_audio_detail(audio_id: str, range: str = RANGE, db: Session = Depends(get_db)):
    r = svc.audio_detail(db, audio_id, range)
    if r is None:
        raise HTTPException(status_code=404, detail="Unknown audio id")
    return r


@router.get("/hashtags")
def get_hashtags(range: str = RANGE, category: Optional[str] = None,
                 sort: str = Query("total", pattern="^(total|growth|rank|emerging)$"), limit: int = LIMIT,
                 q: Optional[str] = None, db: Session = Depends(get_db)):
    _cat(category)
    return svc.hashtags_list(db, range, category, sort, limit, q)


@router.get("/hashtags/{name}")
def get_hashtag_detail(name: str, range: str = RANGE, db: Session = Depends(get_db)):
    r = svc.hashtag_detail(db, name, range)
    if r is None:
        raise HTTPException(status_code=404, detail="Unknown hashtag")
    return r


@router.get("/reels")
def get_reels(range: str = RANGE, hashtag: Optional[str] = None, sort: str = Query("engagement", pattern="^(engagement|velocity)$"),
              limit: int = LIMIT, db: Session = Depends(get_db)):
    return svc.reels_list(db, range, sort, limit, hashtag)


@router.get("/topics")
def get_topics(range: str = RANGE, sort: str = Query("emerging", pattern="^(emerging|volume)$"), limit: int = LIMIT,
               kind: Optional[str] = Query(None, pattern="^(keyword|hashtag)$"), db: Session = Depends(get_db)):
    return svc.topics_list(db, range, sort, limit, kind)


@router.get("/snapshots/dates")
def get_snapshot_dates(section: str, db: Session = Depends(get_db)):
    _section(section)
    return svc.envelope({"section": section, "dates": svc.snapshot_dates(db, section)}, None)


@router.get("/snapshots")
def get_snapshot(section: str, date: str, db: Session = Depends(get_db)):
    _section(section)
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(status_code=422, detail="date must be YYYY-MM-DD")
    return svc.snapshot(db, section, date)


class ExplainIn(BaseModel):
    section: str = Field(pattern="^(audio|hashtags|topics)$")
    key: str = Field(min_length=1, max_length=300)
    refresh: bool = False


@router.post("/explanations")
async def post_explanation(body: ExplainIn, db: Session = Depends(get_db)):
    return svc.envelope(await ai_ig.explain(db, body.section, body.key, refresh=body.refresh), None)


@router.get("/explanations/{explanation_id}")
def get_explanation(explanation_id: int, db: Session = Depends(get_db)):
    r = ai_ig.get_explanation(db, explanation_id)
    if r is None:
        raise HTTPException(status_code=404, detail="Unknown explanation")
    return svc.envelope(r, None)

"""News endpoints (lane B). Read stored rows only; collection happens in providers."""
from datetime import date
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.categories import CATEGORIES
from app.db.session import get_db
from app.services import news as svc
from app.services import news_live
from app.shorts.news_source import review_needed, story_revision

router = APIRouter(prefix="/api/v2", tags=["news"])
RANGE = Query("7d", pattern="^(24h|7d|30d|90d|12m)$")


def _check_category(category: Optional[str]):
    if category and category not in CATEGORIES:
        raise HTTPException(status_code=422, detail=f"Unknown category '{category}'")


@router.get("/news")
def get_news(q: Optional[str] = None, category: Optional[str] = None, geo: Optional[str] = Query(None, min_length=2, max_length=2),
             lang: Optional[str] = Query(None, min_length=2, max_length=5), range: str = RANGE,
             date_from: Optional[date] = Query(None, alias="from"), date_to: Optional[date] = Query(None, alias="to"),
             sort: str = Query("latest", pattern="^(latest|trending)$"), limit: int = Query(20, ge=1, le=100),
             live: bool = False, db: Session = Depends(get_db)):
    _check_category(category)
    extra = {}
    if live and q and q.strip():  # opt-in: fetch the keyword live when stored hits are few
        try:
            extra["live"] = news_live.live_search(db, q, geo)
        except news_live.RateLimited as e:
            return JSONResponse(status_code=429, headers={"Retry-After": str(e.retry_after)}, content={"error": str(e)})
    start, end = svc.resolve_window(range, date_from, date_to)
    items = svc.list_news(db, q, category, geo, lang, start, end, sort, limit)
    return svc.envelope(db, items, geo, range, category, q=q, sort=sort, count=len(items), **extra)


class NewsSearch(BaseModel):
    q: str = Field(min_length=1, max_length=120)
    geo: Optional[str] = Field(None, min_length=2, max_length=2)
    lang: Optional[str] = Field(None, min_length=2, max_length=5)
    range: str = Field("7d", pattern="^(24h|7d|30d|90d|12m)$")
    sort: str = Field("latest", pattern="^(latest|trending)$")
    limit: int = Field(30, ge=1, le=100)
    refresh: bool = False  # fetch live even when enough stored results exist


@router.post("/news/search")
def search_news(body: NewsSearch, db: Session = Depends(get_db)):
    """Keyword news search. Answers from stored articles; with fewer than 10 stored hits (or refresh) it first fetches
    the keyword live from Google News RSS and GDELT, cached 15 min per keyword."""
    q = news_live.clean_keyword(body.q)
    if not q:
        raise HTTPException(status_code=422, detail="Keyword is empty")
    try:
        live = news_live.live_search(db, q, body.geo, force=body.refresh)
    except news_live.RateLimited as e:
        return JSONResponse(status_code=429, headers={"Retry-After": str(e.retry_after)}, content={"error": str(e)})
    start, end = svc.resolve_window(body.range, None, None)
    items = svc.list_news(db, q, None, None, body.lang, start, end, body.sort, body.limit)
    return svc.envelope(db, items, body.geo, body.range, None, q=q, sort=body.sort, count=len(items), live=live)


@router.get("/news/volume")
def get_news_volume(q: Optional[str] = Query(None, min_length=1), range: str = RANGE, db: Session = Depends(get_db)):
    start, _ = svc.resolve_window(range, None, None)
    series = svc.news_volume(db, q, start)
    stored = next((x["points"] for x in series if x["provider"] == "stored_articles"), [])
    # "points" = stored article counts per day (derived), the simple shape the dashboard bar chart reads
    return svc.envelope(db, {"keyword": q, "series": series, "points": stored}, None, range, None, providers=("gdelt", "google_news"))


TITLE_SORT = Query("published", pattern="^(title|source|category|keyword|provider|published)$")


@router.get("/news/titles")
def get_titles(q: Optional[str] = None, source: Optional[str] = None, sort: str = TITLE_SORT,
               direction: str = Query("desc", pattern="^(asc|desc)$"), limit: int = Query(100, ge=1, le=500),
               offset: int = Query(0, ge=0), category: Optional[str] = None, db: Session = Depends(get_db)):
    total, items = svc.list_titles(db, q, source, sort, direction, limit, offset, category)
    return svc.envelope(db, {"total": total, "items": items}, q=q, sort=sort, count=len(items))


@router.get("/news/titles/categories")
def get_title_categories(db: Session = Depends(get_db)):
    return svc.envelope(db, svc.title_categories(db))


@router.get("/news/titles/sources")
def get_title_sources(db: Session = Depends(get_db)):
    return svc.envelope(db, svc.title_sources(db))


@router.get("/news/{article_id}/related")
def get_related(article_id: int, limit: int = Query(20, ge=1, le=100), db: Session = Depends(get_db)):
    res = svc.related_stories(db, article_id, limit)
    if res is None:
        raise HTTPException(status_code=404, detail="Article not found")
    return svc.envelope(db, res)


@router.get("/news/topics/categories")
def news_categories(db: Session = Depends(get_db)):
    from sqlalchemy import func
    from app.db.models import ArticleRow
    counts = dict(db.query(ArticleRow.category, func.count(ArticleRow.id)).filter(ArticleRow.category.isnot(None))
                  .group_by(ArticleRow.category).all())
    return svc.envelope(db, [{"slug": s, "label": l, "articles": counts.get(s, 0)} for s, l in CATEGORIES.items()])


@router.get("/news/articles/{article_id}")
def article_detail(article_id: int, db: Session = Depends(get_db)):
    from app.db.models import ArticleRow
    article = db.get(ArticleRow, article_id)
    if article is None:
        raise HTTPException(status_code=404, detail="Article not found")
    return {"article": {"id": article.id, "title": article.title, "summary": article.summary,
                        "source": article.source, "provider": article.provider, "category": article.category,
                        "url": article.url, "published_at": article.published_at.isoformat() + "Z" if article.published_at else None,
                        "shorts_source_review": review_needed(article.summary, article.url),
                        "shorts_source_revision": story_revision(article)}}

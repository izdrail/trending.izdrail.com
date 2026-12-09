"""Global search across domains, keywords and pages. Ported from trafic services/search.ts."""
from __future__ import annotations

from typing import Any, Dict

from sqlalchemy import text
from sqlalchemy.orm import Session


def global_search(db: Session, q: str, limit: int = 8) -> Dict[str, Any]:
    like = f"%{q}%"
    websites = [dict(r) for r in db.execute(text("""SELECT id, domain, display_name displayName FROM tr_websites
        WHERE domain LIKE :like OR display_name LIKE :like ORDER BY domain LIMIT :lim"""),
        {"like": like, "lim": limit}).mappings().all()]
    keywords = [dict(r) for r in db.execute(text("""SELECT q.query keyword, w.domain website, SUM(q.clicks) clicks
        FROM tr_gsc_queries q JOIN tr_websites w ON w.id = q.website_id
        WHERE q.query LIKE :like GROUP BY q.query, w.domain ORDER BY clicks DESC LIMIT :lim"""),
        {"like": like, "lim": limit}).mappings().all()]
    pages = [dict(r) for r in db.execute(text("""SELECT p.page, w.domain website, SUM(p.clicks) clicks
        FROM tr_gsc_pages p JOIN tr_websites w ON w.id = p.website_id
        WHERE p.page LIKE :like GROUP BY p.page, w.domain ORDER BY clicks DESC LIMIT :lim"""),
        {"like": like, "lim": limit}).mappings().all()]
    return {"websites": websites, "keywords": keywords, "pages": pages}

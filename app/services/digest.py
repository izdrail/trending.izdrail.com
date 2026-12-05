"""Daily digest endpoint (#83): the last 24h in one page - top movers, watchlist alerts and the AI briefing.
Rendered as JSON (default), markdown or RSS. In-app/read-only; nothing is emailed or pushed."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional
from xml.sax.saxutils import escape

from sqlalchemy.orm import Session

from app.db.models import AIInsight
from app.services import trends_query as tq
from app.services.watchlist import list_alerts, list_keywords

SITE_BASE = "https://trending.izdrail.com"


def build_digest(db: Session, now: Optional[datetime] = None) -> dict:
    now = now or datetime.utcnow()
    since = now - timedelta(hours=24)
    movers = tq.ranked_topics(db, "24h", None, None, "rising", 10)
    alerts = [a for a in list_alerts(db, 100) if a.detected_at >= since]
    row = (db.query(AIInsight).filter(AIInsight.kind == "briefing")
           .order_by(AIInsight.created_at.desc()).first())
    briefing = None
    if row:
        briefing = {"text": row.payload.get("text"), "date": row.payload.get("date"),
                    "generated_at": row.created_at.isoformat() + "Z"}
    return {
        "date": f"{now:%Y-%m-%d}",
        "generated_at": now.isoformat() + "Z",
        "movers": [{"topic": i["topic"], "slug": i["slug"], "growth_pct": i["growth_pct"],
                    "score": i["score"], "anomaly": i["anomaly"]} for i in movers],
        "alerts": [{"keyword": a.keyword, "slug": a.slug, "message": a.message,
                    "detected_at": a.detected_at.isoformat() + "Z"} for a in alerts],
        "watchlist": [k.keyword for k in list_keywords(db)],
        "briefing": briefing,
    }


def render_markdown(d: dict) -> str:
    lines = [f"# Trends digest - {d['date']}", ""]
    if d.get("briefing") and d["briefing"].get("text"):
        lines += ["## AI briefing", "", d["briefing"]["text"], ""]
    lines += ["## Rising in the last 24h", ""]
    if d["movers"]:
        for m in d["movers"]:
            g = m["growth_pct"]
            lines.append(f"- **{m['topic']}**" + (f" ({g:+}%)" if g is not None else "")
                         + (" - unusual spike" if m.get("anomaly") else ""))
    else:
        lines.append("- No movers in the last 24h.")
    lines += ["", "## Watchlist alerts", ""]
    if d["alerts"]:
        for a in d["alerts"]:
            lines.append(f"- {a['message']}")
    else:
        lines.append("- No spikes on watched keywords.")
    lines += ["", f"Watching: {', '.join(d['watchlist']) if d['watchlist'] else 'nothing yet'}", ""]
    return "\n".join(lines)


def render_rss(d: dict) -> str:
    items = []
    if d.get("briefing") and d["briefing"].get("text"):
        items.append(f"<item><title>AI briefing {d['date']}</title><link>{SITE_BASE}/</link>"
                     f"<description>{escape(d['briefing']['text'])}</description></item>")
    for m in d["movers"]:
        g = m["growth_pct"]
        desc = f"Rising in the last 24h" + (f": {g:+}% growth" if g is not None else "")
        items.append(f"<item><title>{escape(m['topic'])}</title><link>{SITE_BASE}/keyword/{escape(m['slug'])}</link>"
                     f"<description>{escape(desc)}</description></item>")
    for a in d["alerts"]:
        items.append(f"<item><title>Alert: {escape(a['keyword'])}</title>"
                     f"<link>{SITE_BASE}/keyword/{escape(a['slug'])}</link>"
                     f"<description>{escape(a['message'])}</description></item>")
    return ("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
            "<rss version=\"2.0\"><channel>"
            f"<title>Trends digest</title><link>{SITE_BASE}/</link>"
            f"<description>Daily trends digest for {d['date']}</description>"
            + "".join(items) + "</channel></rss>")

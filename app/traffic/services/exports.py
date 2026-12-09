"""CSV and PDF exports ported from trafic services/exports.ts. PDFs use reportlab (pure Python).
Every report records its filters, period and data freshness.
"""
from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.traffic.dates import Range
from app.traffic.services import metrics
from app.traffic.services.keywords import opportunities


def _to_csv(rows: List[Dict[str, Any]], columns: Optional[List[str]] = None) -> str:
    """RFC 4180-ish CSV via the stdlib writer (QUOTE_MINIMAL matches trafic's quote-when-needed)."""
    if not rows:
        return (",".join(columns) + "\n") if columns else ""
    cols = columns or list(rows[0].keys())
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(cols)
    for r in rows:
        w.writerow(["" if r.get(c) is None else r.get(c) for c in cols])
    return buf.getvalue()


def export_csv(db: Session, section: str, website_ids: Optional[List[int]], rng: Range) -> str:
    if section == "websites":
        return _to_csv(metrics.per_site_table(db, rng))
    if section == "queries":
        return _to_csv(metrics.top_queries(db, website_ids, rng, 5000, 0)["rows"])
    if section == "opportunities":
        return _to_csv([{k: o[k] for k in ("keyword", "website", "gscClicks", "gscImpressions", "gscPosition",
                                           "bingClicks", "bingImpressions", "bingPosition", "previousPosition",
                                           "score", "explanation", "source")} for o in opportunities(db, website_ids)])
    raise ValueError(f"unknown export section {section}")


def export_pdf(db: Session, website_ids: Optional[List[int]], rng: Range, prev: Range, demo: bool = False) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    sites = metrics.resolve_websites(db, website_ids)
    if sites:
        placeholders = ", ".join(f":s{i}" for i in range(len(sites)))
        params = {f"s{i}": s for i, s in enumerate(sites)}
        names = [r[0] for r in db.execute(text(f"SELECT display_name FROM tr_websites WHERE id IN ({placeholders})"), params).all()]
        insights = [dict(r) for r in db.execute(text(f"""SELECT title, body, confidence, created_at FROM tr_insights
            WHERE website_id IS NULL OR website_id IN ({placeholders})
            ORDER BY CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, id LIMIT 10"""), params).mappings().all()]
    else:
        names, insights = [], []
    kpis = metrics.overview(db, website_ids, rng, prev)
    fresh = metrics.freshness(db, website_ids)
    opps = opportunities(db, website_ids)[:10]

    def fmt(v, digits=0):
        if v is None:
            return "n/a"
        return f"{v:,.{digits}f}"

    def pct(v):
        return "n/a" if v is None else f"{'+' if v >= 0 else ''}{v:.1f}%"

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    left, y = 50, height - 50

    def line(txt, size=9, color=colors.HexColor("#111111"), dy=13):
        nonlocal y
        c.setFont("Helvetica", size)
        c.setFillColor(color)
        c.drawString(left, y, txt[:160])
        y -= dy

    c.setFont("Helvetica-Bold", 22)
    c.setFillColor(colors.HexColor("#7c3aed"))
    c.drawString(left, y, "Trafic Analytics")
    y -= 20
    line(f"Report: {rng[0]} to {rng[1]} (vs {prev[0]} to {prev[1]})", 12, colors.HexColor("#333333"), 16)
    line(f"Websites: {', '.join(names) if names else 'all'}", 10, colors.HexColor("#333333"))
    if demo:
        line("DEMO MODE - all figures on this report are mock data.", 10, colors.HexColor("#b45309"))
    y -= 8

    line("Key metrics", 14, colors.HexColor("#111111"), 18)
    line(f"{'Metric':<26}{'Current':>10}{'Previous':>15}{'Change':>11}   Source", 9)
    c.setStrokeColor(colors.HexColor("#cccccc"))
    c.line(left, y + 4, width - 50, y + 4)
    rows = [
        ("GSC clicks", fmt(kpis["gsc_clicks"]["current"]), fmt(kpis["gsc_clicks"]["previous"]), pct(kpis["gsc_clicks"]["pctChange"]), "Search Console"),
        ("GSC impressions", fmt(kpis["gsc_impressions"]["current"]), fmt(kpis["gsc_impressions"]["previous"]), pct(kpis["gsc_impressions"]["pctChange"]), "Search Console"),
        ("Search CTR", f"{kpis['search_ctr']['current'] * 100:.2f}%" if kpis["search_ctr"]["current"] is not None else "n/a",
         f"{kpis['search_ctr']['previous'] * 100:.2f}%" if kpis["search_ctr"]["previous"] is not None else "n/a", pct(kpis["search_ctr"]["pctChange"]), "Search Console"),
        ("Avg. position", fmt(kpis["avg_position"]["current"], 1), fmt(kpis["avg_position"]["previous"], 1), pct(kpis["avg_position"]["pctChange"]), "Search Console"),
        ("GA4 sessions", fmt(kpis["ga4_sessions"]["current"]), fmt(kpis["ga4_sessions"]["previous"]), pct(kpis["ga4_sessions"]["pctChange"]), "GA4"),
        ("Organic sessions", fmt(kpis["organic_sessions"]["current"]), fmt(kpis["organic_sessions"]["previous"]), pct(kpis["organic_sessions"]["pctChange"]), "GA4"),
        ("Bing clicks", fmt(kpis["bing_clicks"]["current"]), fmt(kpis["bing_clicks"]["previous"]), pct(kpis["bing_clicks"]["pctChange"]), "Bing Webmaster"),
        ("Bing impressions", fmt(kpis["bing_impressions"]["current"]), fmt(kpis["bing_impressions"]["previous"]), pct(kpis["bing_impressions"]["pctChange"]), "Bing Webmaster"),
        ("Bing CTR", f"{kpis['bing_ctr']['current'] * 100:.2f}%" if kpis["bing_ctr"]["current"] is not None else "n/a",
         f"{kpis['bing_ctr']['previous'] * 100:.2f}%" if kpis["bing_ctr"]["previous"] is not None else "n/a", pct(kpis["bing_ctr"]["pctChange"]), "Bing Webmaster"),
    ]
    for r in rows:
        line(f"{r[0]:<26}{r[1]:>10}{r[2]:>15}{r[3]:>11}   {r[4]}")
    y -= 8

    if opps:
        line("Top keyword opportunities", 14, colors.HexColor("#111111"), 18)
        for o in opps:
            pos = o["gscPosition"] if o["gscPosition"] is not None else o["bingPosition"]
            line(f"[{o['score']}] {o['keyword']} ({o['website']}) - pos {f'{pos:.0f}' if pos is not None else '?'}: {o['explanation']}")
        y -= 8

    if insights:
        line("Insights", 14, colors.HexColor("#111111"), 18)
        for i in insights:
            line(f"{i['title']} [{i['confidence']}]", 9)
            line(str(i["body"]), 9, colors.HexColor("#555555"))
        y -= 8

    line(f"Data freshness - GSC: {fresh['gsc'] or 'no data'}, GA4: {fresh['ga4'] or 'no data'}, Bing: {fresh['bing'] or 'no data'}.", 9, colors.HexColor("#777777"))
    line("All figures are first-party measurements from Search Console, GA4 and Bing Webmaster Tools.", 9, colors.HexColor("#777777"))
    line(f"Generated {datetime.now(timezone.utc).isoformat()} by Trafic Analytics.", 9, colors.HexColor("#777777"))
    c.save()
    return buf.getvalue()

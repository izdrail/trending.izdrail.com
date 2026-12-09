"""Content ideas ported from trafic services/content-ideas.ts: article titles to write, per site,
from real GSC and Bing data. Rules choose the target queries and write a deterministic title; the AI
may only reword the title, and its output is dropped unless it adds no numbers beyond the query and
evidence. Trending has no demo sites (schema drops demo flags), so the demo-site filter is gone.
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.traffic.dates import Range, previous_range
from app.traffic.services.insights import expected_ctr, ungrounded_numbers, _try_complete

KIND_RANK = {"page2": 0, "low_ctr": 1, "rising": 2, "gap": 3, "bing": 4}
PER_SITE = 8
QUESTION = re.compile(r"^(how|what|why|when|where|which|who|can|does|do|is|are|should)\b", re.I)
COMMERCIAL = re.compile(r"\b(best|top|vs|versus|review|reviews|cheap|price|pricing|alternative|alternatives|compare)\b", re.I)
SMALL = {"a", "an", "and", "as", "at", "for", "in", "of", "on", "or", "the", "to", "vs", "with"}


def title_case(q: str) -> str:
    words = q.strip().split()
    return " ".join(w.lower() if i > 0 and w.lower() in SMALL else w[0].upper() + w[1:] for i, w in enumerate(words))


def idea_title(query: str, kind: str) -> str:
    """Deterministic working title for a target query."""
    q = re.sub(r"\s+", " ", query.strip())
    if QUESTION.match(q):
        return f"{q[0].upper()}{re.sub(r'[?]+$', '', q[1:])}? A Step-by-Step Answer"
    if COMMERCIAL.search(q):
        return f"{title_case(q)}: Options Compared"
    return f"{title_case(q)}: What You Need to Know" if kind == "low_ctr" else f"{title_case(q)}: A Complete Guide"


def _gsc_agg(db: Session, wid: int, r: Range) -> Dict[str, dict]:
    rows = db.execute(text("""SELECT query, SUM(clicks) clicks, SUM(impressions) impressions,
        SUM(position * impressions) * 1.0 / SUM(impressions) position
        FROM tr_gsc_queries WHERE website_id = :wid AND date BETWEEN :frm AND :to AND source <> 'demo'
        GROUP BY query HAVING SUM(impressions) > 0"""), {"wid": wid, "frm": r[0], "to": r[1]}).mappings().all()
    return {q["query"].lower(): {"clicks": float(q["clicks"]), "impressions": float(q["impressions"]),
                                 "position": float(q["position"])} for q in rows}


def _bing_agg(db: Session, wid: int, r: Range) -> Dict[str, dict]:
    rows = db.execute(text("""SELECT query, SUM(clicks) clicks, SUM(impressions) impressions,
        AVG(avg_impression_position) position FROM tr_bing_queries
        WHERE website_id = :wid AND date BETWEEN :frm AND :to AND source <> 'demo'
        GROUP BY query HAVING SUM(impressions) > 0"""), {"wid": wid, "frm": r[0], "to": r[1]}).mappings().all()
    return {q["query"].lower(): {"clicks": float(q["clicks"]), "impressions": float(q["impressions"]),
                                 "position": float(q["position"] or 0)} for q in rows}


def _priority_for(kind: str, imp: float) -> str:
    if imp >= 1000 or (kind == "page2" and imp >= 300):
        return "high"
    if imp >= 200 or (kind == "page2" and imp >= 100):
        return "medium"
    return "low"


def content_idea_candidates(db: Session, rng: Range) -> List[Dict[str, Any]]:
    prev = previous_range(rng)
    sites = db.execute(text("SELECT id, domain FROM tr_websites WHERE active = 1 ORDER BY domain")).mappings().all()
    all_ideas: List[Dict[str, Any]] = []
    for s in sites:
        brand = re.sub(r"[^a-z0-9]", "", re.sub(r"\.[a-z.]+$", "", s["domain"], flags=re.I).lower())
        link = f"/keywords?websites={s['id']}"
        cur, prv, bing = _gsc_agg(db, s["id"], rng), _gsc_agg(db, s["id"], prev), _bing_agg(db, s["id"], rng)
        best: Dict[str, Dict[str, Any]] = {}

        def add(query: str, kind: str, q: dict, evidence: str) -> None:
            key = query.lower()
            if len(key) < 4 or not re.search(r"[a-z]{3}", key, re.I):
                return
            if len(brand) >= 4 and brand in re.sub(r"[^a-z0-9]", "", key):
                return  # brand queries are not article topics
            old = best.get(key)
            if old and KIND_RANK[old["kind"]] <= KIND_RANK[kind]:
                return
            best[key] = {"websiteId": s["id"], "kind": kind, "priority": _priority_for(kind, q["impressions"]),
                         "title": idea_title(query, kind), "targetQuery": query, "impressions": q["impressions"],
                         "clicks": q["clicks"], "position": round(q["position"], 1) if q["position"] > 0 else None,
                         "evidence": evidence, "link": link}

        for query, q in cur.items():
            ctr = q["clicks"] / q["impressions"]
            if 10 < q["position"] <= 20 and q["impressions"] >= 50:
                add(query, "page2", q, f"Ranks at position {q['position']:.1f} with {q['impressions']:.0f} impressions and "
                    f"{q['clicks']:.0f} clicks. A dedicated, stronger article can move it onto page 1.")
            elif q["position"] <= 10 and q["impressions"] >= 200 and ctr < expected_ctr(q["position"]) * 0.4:
                add(query, "low_ctr", q, f"Ranks at position {q['position']:.1f} but only {q['clicks']:.0f} clicks from "
                    f"{q['impressions']:.0f} impressions (CTR {ctr * 100:.2f}%). Publish a sharper article for this intent "
                    "or retitle the current page.")
            p = prv.get(query)
            if p and p["impressions"] >= 20 and q["impressions"] >= 40 and q["impressions"] >= p["impressions"] * 2 and q["position"] > 3:
                add(query, "rising", q, f"Impressions rose from {p['impressions']:.0f} to {q['impressions']:.0f} against the previous "
                    f"period, ranking at position {q['position']:.1f}. Demand is growing and no page owns it yet.")
            elif not p and q["impressions"] >= 40 and q["position"] > 3:
                add(query, "rising", q, f"New in this period: {q['impressions']:.0f} impressions at position {q['position']:.1f}, "
                    "none in the previous period.")
            if q["position"] > 20 and q["impressions"] >= 30:
                add(query, "gap", q, f"{q['impressions']:.0f} impressions but the best page ranks at position {q['position']:.1f}. "
                    "The site has no strong page for this topic.")
        for query, q in bing.items():
            if query not in cur and q["impressions"] >= 20:
                add(query, "bing", q, f"Seen in Bing with {q['impressions']:.0f} impressions and {q['clicks']:.0f} clicks, and absent "
                    "from Google Search Console. Cover it to win the same intent on Google.")
        all_ideas.extend(sorted(best.values(), key=lambda i: -i["impressions"])[:PER_SITE])
    rank = {"high": 0, "medium": 1, "low": 2}
    return sorted(all_ideas, key=lambda i: (rank[i["priority"]], -i["impressions"]))


def generate_content_ideas(db: Session, rng: Range, use_ai: bool,
                           complete: Optional[Callable[[str], Any]] = None) -> int:
    """Replace all stored ideas with a fresh run. Titles are reworded by AI only for high/medium ideas."""
    ideas = content_idea_candidates(db, rng)
    prev = previous_range(rng)
    snapshot = f"{rng[0]}..{rng[1]} vs {prev[0]}..{prev[1]}"
    rows = []
    calls = 0
    for i in ideas:
        title, source = i["title"], "rules"
        if use_ai and i["priority"] != "low" and calls < 20:
            calls += 1
            prompt = (f'You are an SEO editor. Write ONE article title (max 70 characters) that targets the search query '
                      f'"{i["targetQuery"]}". Match the search intent, be specific, no clickbait, no year, no numbers unless they '
                      f'are in the query. Reply with the title only.\nEvidence: {i["evidence"]}\nWorking title: {i["title"]}')
            raw = (complete or _try_complete)(prompt)
            if asyncio.iscoroutine(raw):
                raw = asyncio.run(raw)
            ai = (raw or "").strip().strip("\"' \t")
            if ai and 15 <= len(ai) <= 100 and "\n" not in ai and not ungrounded_numbers(ai, f"{i['targetQuery']} {i['title']}"):
                title, source = ai, "ai"
        rows.append({"i": {**i, "title": title}, "source": source})
    db.execute(text("DELETE FROM tr_content_ideas"))
    for r in rows:
        i = r["i"]
        db.execute(text("""INSERT INTO tr_content_ideas (website_id, kind, priority, title, target_query, impressions, clicks,
            position, evidence, link, source, snapshot_ref, created_at)
            VALUES (:wid, :kind, :pri, :title, :tq, :imp, :clk, :pos, :ev, :link, :src, :snap, :now)"""),
            {"wid": i["websiteId"], "kind": i["kind"], "pri": i["priority"], "title": i["title"], "tq": i["targetQuery"],
             "imp": i["impressions"], "clk": i["clicks"], "pos": i["position"], "ev": i["evidence"], "link": i["link"],
             "src": r["source"], "snap": snapshot, "now": datetime.now(timezone.utc)})
    db.commit()
    return len(rows)


def list_content_ideas(db: Session, website_id: Optional[int], limit: int, offset: int) -> Dict[str, Any]:
    clause = " WHERE c.website_id = :wid" if website_id else ""
    params = {"wid": website_id} if website_id else {}
    total = db.execute(text(f"SELECT COUNT(*) n FROM tr_content_ideas c{clause}"), params).scalar()
    rows = [dict(r) for r in db.execute(text(f"""SELECT c.*, w.domain website_domain FROM tr_content_ideas c
        JOIN tr_websites w ON w.id = c.website_id {clause}
        ORDER BY CASE c.priority WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, c.impressions DESC, c.id
        LIMIT :lim OFFSET :off"""), {**params, "lim": limit, "off": offset}).mappings().all()]
    return {"rows": rows, "total": total}

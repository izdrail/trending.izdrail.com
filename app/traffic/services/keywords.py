"""Keyword intelligence ported from trafic server/src/services/keywords.ts. First-party sources
only: GSC queries, Bing Webmaster and Yandex Webmaster query stats. No third-party
volume/difficulty estimates - every number shown is measured by a search engine.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.traffic.dates import add_days, today
from app.traffic.services.metrics import resolve_websites


def _site_clause(website_ids: Optional[List[int]], alias: str):
    if not website_ids:
        return "", {}
    placeholders = ", ".join(f":w{i}" for i in range(len(website_ids)))
    return f" AND {alias}.website_id IN ({placeholders})", {f"w{i}": w for i, w in enumerate(website_ids)}


def _gsc_window(db: Session, sites: List[int], w, search: Optional[str] = None):
    f, p = _site_clause(sites, "q")
    like = " AND q.query LIKE :q" if search else ""
    params = {"frm": w[0], "to": w[1], **p}
    if search:
        params["q"] = f"%{search}%"
    return [dict(r) for r in db.execute(text(f"""SELECT q.query, w.domain website, SUM(q.clicks) clicks, SUM(q.impressions) impressions,
        CASE WHEN SUM(q.impressions) > 0 THEN SUM(q.position * q.impressions) * 1.0 / SUM(q.impressions) END position
        FROM tr_gsc_queries q JOIN tr_websites w ON w.id = q.website_id
        WHERE q.date BETWEEN :frm AND :to{f}{like}
        GROUP BY q.query, w.domain"""), params).mappings().all()]


def _bing_window(db: Session, sites: List[int], w):
    f, p = _site_clause(sites, "q")
    return [dict(r) for r in db.execute(text(f"""SELECT q.query, w.domain website, SUM(q.clicks) clicks, SUM(q.impressions) impressions,
        CASE WHEN SUM(q.impressions) > 0 THEN SUM(q.avg_impression_position * q.impressions) * 1.0 / SUM(q.impressions) END position
        FROM tr_bing_queries q JOIN tr_websites w ON w.id = q.website_id
        WHERE q.date BETWEEN :frm AND :to{f}
        GROUP BY q.query, w.domain"""), {"frm": w[0], "to": w[1], **p}).mappings().all()]


def _yandex_window(db: Session, sites: List[int], w):
    f, p = _site_clause(sites, "q")
    return [dict(r) for r in db.execute(text(f"""SELECT q.query, w.domain website, SUM(q.clicks) clicks, SUM(q.impressions) impressions,
        CASE WHEN SUM(q.impressions) > 0 THEN SUM(q.avg_show_position * q.impressions) * 1.0 / SUM(q.impressions) END position
        FROM tr_yandex_queries q JOIN tr_websites w ON w.id = q.website_id
        WHERE q.date BETWEEN :frm AND :to AND q.source <> 'demo'{f}
        GROUP BY q.query, w.domain"""), {"frm": w[0], "to": w[1], **p}).mappings().all()]


def keyword_table(db: Session, website_ids: Optional[List[int]], search: Optional[str] = None,
                  sort: Optional[str] = None, dir: Optional[str] = None,
                  page: int = 1, page_size: int = 50) -> Dict[str, Any]:
    """Unified keyword table: GSC, Bing and Yandex query stats per (keyword, website), joined on
    exact query match. Position change compares the current 28 days with the 28 days before (GSC,
    impression-weighted)."""
    sites = resolve_websites(db, website_ids)
    page = max(1, page)
    page_size = min(200, max(10, page_size))
    to = add_days(today(), -1)
    cur = (add_days(to, -27), to)
    prev = (add_days(to, -55), add_days(to, -28))

    cur_g = _gsc_window(db, sites, cur, search)
    prev_g = _gsc_window(db, sites, prev)
    cur_b = _bing_window(db, sites, cur)
    cur_y = _yandex_window(db, sites, cur)

    def matches(q):
        return not search or search.lower() in str(q).lower()

    prev_map = {f"{r['website']}|{r['query']}": r["position"] for r in prev_g}
    bing_map = {f"{r['website']}|{r['query']}": r for r in cur_b}
    yandex_map = {f"{r['website']}|{r['query']}": r for r in cur_y}

    def build(query, website, g=None):
        key = f"{website}|{query}"
        b, y = bing_map.get(key), yandex_map.get(key)
        prev_pos = prev_map.get(key) if g else None
        pos = g["position"] if g else None
        return {
            "keyword": str(query), "website": str(website),
            "gscClicks": int(g["clicks"]) if g else 0, "gscImpressions": int(g["impressions"]) if g else 0,
            "gscCtr": (g["clicks"] / g["impressions"]) if g and g["impressions"] else None,
            "gscPosition": pos,
            "bingClicks": int(b["clicks"]) if b else 0, "bingImpressions": int(b["impressions"]) if b else 0,
            "bingPosition": b["position"] if b else None,
            "yandexClicks": int(y["clicks"]) if y else 0, "yandexImpressions": int(y["impressions"]) if y else 0,
            "yandexPosition": y["position"] if y else None,
            "previousPosition": prev_pos,
            "positionChange": (prev_pos - pos) if pos is not None and prev_pos is not None else None,
            "source": "+".join(x for x in ("gsc" if g else "", "bing" if b else "", "yandex" if y else "") if x),
        }

    rows = [build(g["query"], g["website"], g) for g in cur_g]
    seen = {f"{g['website']}|{g['query']}" for g in cur_g}
    for r in cur_b + cur_y:
        key = f"{r['website']}|{r['query']}"
        if key in seen or not matches(r["query"]):
            continue
        seen.add(key)
        rows.append(build(r["query"], r["website"]))

    # Every table column is sortable; rows without a value always sort last.
    sortable = {
        "keyword": lambda r: r["keyword"].lower(),
        "website": lambda r: r["website"].lower(),
        "source": lambda r: r["source"],
        "clicks": lambda r: r["gscClicks"] + r["bingClicks"] + r["yandexClicks"],
        "impressions": lambda r: r["gscImpressions"] + r["bingImpressions"] + r["yandexImpressions"],
        "position": lambda r: r["gscPosition"] if r["gscPosition"] is not None else (r["bingPosition"] if r["bingPosition"] is not None else r["yandexPosition"]),
        "bing": lambda r: r["bingPosition"],
        "yandex": lambda r: r["yandexPosition"],
        "change": lambda r: r["positionChange"],
    }
    sort_fn = sortable.get(sort or "impressions", sortable["impressions"])
    direction = 1 if dir == "asc" else -1

    import functools

    def _cmp(a, b):
        x, y = sort_fn(a), sort_fn(b)
        if x is None or y is None:
            if x is not None:
                return -1
            if y is not None:
                return 1
        elif x != y:
            d = (str(x) > str(y)) - (str(x) < str(y)) if isinstance(x, str) or isinstance(y, str) else (x > y) - (x < y)
            if d != 0:
                return d * direction
        return (a["keyword"] > b["keyword"]) - (a["keyword"] < b["keyword"])

    rows.sort(key=functools.cmp_to_key(_cmp))
    return {"rows": rows[(page - 1) * page_size: page * page_size], "total": len(rows)}


def movements(db: Session, website_ids: Optional[List[int]]) -> List[Dict[str, Any]]:
    """Keyword movements: GSC impression-weighted position, current 28d vs prior 28d."""
    rows = keyword_table(db, website_ids, page_size=200, sort="impressions")["rows"]
    out = []
    for r in rows:
        ch, pos, prev = r["positionChange"], r["gscPosition"], r["previousPosition"]
        if ch is not None and pos is not None and prev is not None:
            base = {"keyword": r["keyword"], "website": r["website"], "position": pos, "previousPosition": prev, "change": ch}
            if ch >= 5:
                out.append({**base, "type": "gainer", "detail": f"up {ch:.1f} positions"})
            if ch <= -5:
                out.append({**base, "type": "loser", "detail": f"down {abs(ch):.1f} positions"})
            if prev > 3 and pos <= 3:
                out.append({**base, "type": "entered_top3", "detail": "entered top 3"})
            if prev > 10 and pos <= 10:
                out.append({**base, "type": "entered_top10", "detail": "entered top 10"})
            if prev > 20 and pos <= 20:
                out.append({**base, "type": "entered_top20", "detail": "entered top 20"})
            if prev <= 10 and pos > 10:
                out.append({**base, "type": "left_top10", "detail": "left top 10"})
        elif pos is not None and prev is None and r["gscImpressions"] >= 50:
            out.append({"type": "new", "keyword": r["keyword"], "website": r["website"], "position": pos,
                        "previousPosition": None, "change": None, "detail": "newly discovered"})
        if r["gscImpressions"] >= 500 and r["gscCtr"] is not None and r["gscCtr"] < 0.01:
            out.append({"type": "low_ctr", "keyword": r["keyword"], "website": r["website"], "position": pos,
                        "previousPosition": prev, "change": ch,
                        "detail": f"{r['gscImpressions']} impressions, CTR {r['gscCtr'] * 100:.2f}%"})
    return out


OPPORTUNITY_WEIGHTS = {"position": 0.35, "traction": 0.25, "ctrGap": 0.20, "crossEngine": 0.20}


def _expected_ctr(position: float) -> float:
    if position <= 1:
        return 0.28
    if position <= 3:
        return 0.15
    if position <= 5:
        return 0.08
    if position <= 10:
        return 0.04
    if position <= 20:
        return 0.015
    return 0.005


def opportunities(db: Session, website_ids: Optional[List[int]]) -> List[Dict[str, Any]]:
    """Transparent opportunity scoring (measured data only). Weights are surfaced by the API so the
    UI can explain every score. Score 0..100: a heuristic prioritisation aid, not an SEO measurement."""
    rows = keyword_table(db, website_ids, page_size=200, sort="impressions")["rows"]
    out = []
    for r in rows:
        pos = r["gscPosition"] if r["gscPosition"] is not None else (r["bingPosition"] if r["bingPosition"] is not None else r["yandexPosition"])
        if pos is None:
            continue
        impressions = r["gscImpressions"] + r["bingImpressions"] + r["yandexImpressions"]
        pos_factor = 0.2 if pos <= 3 else 0.7 if pos <= 10 else 1 if pos <= 30 else 0.3
        traction = min(1, impressions / 1000)
        ctr_gap = max(0, _expected_ctr(pos) - (r["gscCtr"] or 0)) * 10
        cross_engine = 1 if "+" in r["source"] else 0
        factors = {"position": pos_factor, "traction": traction, "ctrGap": min(1, ctr_gap), "crossEngine": cross_engine}
        score = round(100 * (pos_factor * OPPORTUNITY_WEIGHTS["position"] + traction * OPPORTUNITY_WEIGHTS["traction"]
                             + min(1, ctr_gap) * OPPORTUNITY_WEIGHTS["ctrGap"] + cross_engine * OPPORTUNITY_WEIGHTS["crossEngine"]))
        if score < 25:
            continue
        reasons = []
        if 10 < pos <= 30:
            reasons.append(f"ranks #{pos:.0f} - within reach of page 1")
        if 3 < pos <= 10:
            reasons.append(f"ranks #{pos:.0f} - push into top 3")
        if ctr_gap > 0.02:
            reasons.append("CTR below expectation for its position")
        if cross_engine:
            reasons.append("demand on both Google and Bing" if r["source"] == "gsc+bing"
                           else f"demand on several engines ({r['source'].replace('+', ', ')})")
        out.append({**r, "score": score, "factors": factors, "explanation": "; ".join(reasons) or "balanced scoring factors"})
    return sorted(out, key=lambda o: -o["score"])[:50]

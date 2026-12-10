"""Metrics service ported from trafic server/src/services/metrics.ts. Aggregation rules:
CTR = sum(clicks)/sum(impressions); position = impression-weighted mean; rates are recomputed
from summed numerator/denominator, never averaged. Table names get the tr_ prefix; SQL is otherwise
identical so responses match trafic's API exactly (camelCase keys included).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.traffic.dates import Range, each_day


def pct_change(cur: float, prev: float) -> Optional[float]:
    if prev == 0:
        return None  # never divide by zero - UI shows "n/a"
    return ((cur - prev) / prev) * 100


def _site_filter(website_ids: Optional[List[int]]):
    """Returns (clause, params) with named binds for SQLAlchemy text()."""
    if not website_ids:
        return "", {}
    placeholders = ", ".join(f":w{i}" for i in range(len(website_ids)))
    return f" AND website_id IN ({placeholders})", {f"w{i}": w for i, w in enumerate(website_ids)}


def resolve_websites(db: Session, website_ids: Optional[List[int]]) -> List[int]:
    if website_ids:
        return website_ids
    rows = db.execute(text("SELECT id FROM tr_websites WHERE active = 1")).all()
    return [r[0] for r in rows]


def _one(db: Session, sql: str, params: dict):
    return db.execute(text(sql), params).mappings().one()


def _gsc_agg(db: Session, sites: List[int], r: Range) -> Dict[str, float]:
    f, p = _site_filter(sites)
    row = _one(db, f"""SELECT COALESCE(SUM(clicks),0) c, COALESCE(SUM(impressions),0) i
        FROM tr_daily_gsc_metrics WHERE date BETWEEN :frm AND :to{f}""", {"frm": r[0], "to": r[1], **p})
    return {"clicks": row["c"], "impressions": row["i"]}


def _gsc_weighted_position(db: Session, sites: List[int], r: Range) -> Optional[float]:
    f, p = _site_filter(sites)
    row = _one(db, f"""SELECT SUM(position * impressions) wp, SUM(impressions) i
        FROM tr_daily_gsc_metrics WHERE date BETWEEN :frm AND :to{f}""", {"frm": r[0], "to": r[1], **p})
    if not row["i"]:
        return None
    return (row["wp"] or 0) / row["i"]


def _ga4_agg(db: Session, sites: List[int], r: Range) -> Dict[str, float]:
    f, p = _site_filter(sites)
    row = _one(db, f"""SELECT COALESCE(SUM(sessions),0) s, COALESCE(SUM(active_users),0) au,
        COALESCE(SUM(organic_sessions),0) os, COALESCE(SUM(new_users),0) nu,
        COALESCE(SUM(engaged_sessions),0) es, COALESCE(SUM(views),0) v
        FROM tr_daily_ga4_metrics WHERE date BETWEEN :frm AND :to{f}""", {"frm": r[0], "to": r[1], **p})
    return {"sessions": row["s"], "activeUsers": row["au"], "organicSessions": row["os"],
            "newUsers": row["nu"], "engagedSessions": row["es"], "views": row["v"]}


def _bing_agg(db: Session, sites: List[int], r: Range) -> Dict[str, float]:
    f, p = _site_filter(sites)
    row = _one(db, f"""SELECT COALESCE(SUM(clicks),0) c, COALESCE(SUM(impressions),0) i
        FROM tr_daily_bing_metrics WHERE date BETWEEN :frm AND :to{f}""", {"frm": r[0], "to": r[1], **p})
    return {"clicks": row["c"], "impressions": row["i"]}


def _bing_weighted_position(db: Session, sites: List[int], r: Range) -> Optional[float]:
    f, p = _site_filter(sites)
    row = _one(db, f"""SELECT SUM(avg_impression_position * impressions) wp, SUM(impressions) i
        FROM tr_bing_queries WHERE date BETWEEN :frm AND :to{f}""", {"frm": r[0], "to": r[1], **p})
    if not row["i"]:
        return None
    return (row["wp"] or 0) / row["i"]


def _yandex_agg(db: Session, sites: List[int], r: Range) -> Dict[str, float]:
    f, p = _site_filter(sites)
    row = _one(db, f"""SELECT COALESCE(SUM(clicks),0) c, COALESCE(SUM(impressions),0) i
        FROM tr_daily_yandex_metrics WHERE date BETWEEN :frm AND :to{f}""", {"frm": r[0], "to": r[1], **p})
    return {"clicks": row["c"], "impressions": row["i"]}


def _yandex_weighted_position(db: Session, sites: List[int], r: Range) -> Optional[float]:
    f, p = _site_filter(sites)
    row = _one(db, f"""SELECT SUM(position * impressions) wp, SUM(impressions) i
        FROM tr_daily_yandex_metrics WHERE position IS NOT NULL AND date BETWEEN :frm AND :to{f}""",
        {"frm": r[0], "to": r[1], **p})
    if not row["i"]:
        return None
    return (row["wp"] or 0) / row["i"]


def _cloudflare_agg(db: Session, sites: List[int], r: Range) -> Dict[str, float]:
    f, p = _site_filter(sites)
    row = _one(db, f"""SELECT COALESCE(SUM(requests),0) rq, COALESCE(SUM(visits),0) v,
        COALESCE(SUM(page_views),0) pv, COALESCE(SUM(threats),0) t
        FROM tr_daily_cloudflare_metrics WHERE date BETWEEN :frm AND :to{f}""", {"frm": r[0], "to": r[1], **p})
    return {"requests": row["rq"], "visits": row["v"], "pageViews": row["pv"], "threats": row["t"]}


def _last_updated(db: Session, table: str, sites: List[int]) -> Optional[str]:
    f, p = _site_filter(sites)
    row = _one(db, f"SELECT MAX(date) d FROM {table} WHERE 1=1{f}", p)
    return row["d"]


def sparse_previous(c: Optional[float], p: Optional[float]) -> bool:
    """True when the comparison baseline is near-empty history, so a percent delta would mislead
    (e.g. +7812% vs 8 clicks on a freshly imported site). Counts only: ratios stay below the
    current>=50 gate and are never flagged."""
    if c is None or p is None or p <= 0:
        return False
    return c >= 50 and p <= max(10.0, c * 0.05)


def _kpi(c: Optional[float], p: Optional[float], source: str, updated: Optional[str]) -> Dict[str, Any]:
    return {"current": c, "previous": p,
            "absChange": (c - p) if c is not None and p is not None else None,
            "pctChange": pct_change(c, p) if c is not None and p is not None else None,
            "sparsePrevious": sparse_previous(c, p),
            "source": source, "lastUpdated": updated}


def overview(db: Session, website_ids: Optional[List[int]], rng: Range, prev: Range) -> Dict[str, Any]:
    sites = resolve_websites(db, website_ids)
    cur, prv = _gsc_agg(db, sites, rng), _gsc_agg(db, sites, prev)
    pos_cur, pos_prev = _gsc_weighted_position(db, sites, rng), _gsc_weighted_position(db, sites, prev)
    g_cur, g_prev = _ga4_agg(db, sites, rng), _ga4_agg(db, sites, prev)
    b_cur, b_prev = _bing_agg(db, sites, rng), _bing_agg(db, sites, prev)
    b_pos_cur, b_pos_prev = _bing_weighted_position(db, sites, rng), _bing_weighted_position(db, sites, prev)
    gsc_upd = _last_updated(db, "tr_daily_gsc_metrics", sites)
    ga4_upd = _last_updated(db, "tr_daily_ga4_metrics", sites)
    bing_upd = _last_updated(db, "tr_daily_bing_metrics", sites)
    y_cur, y_prev = _yandex_agg(db, sites, rng), _yandex_agg(db, sites, prev)
    yandex_upd = _last_updated(db, "tr_daily_yandex_metrics", sites)
    c_cur, c_prev = _cloudflare_agg(db, sites, rng), _cloudflare_agg(db, sites, prev)
    cf_upd = _last_updated(db, "tr_daily_cloudflare_metrics", sites)

    ctr_c = cur["clicks"] / cur["impressions"] if cur["impressions"] else None
    ctr_p = prv["clicks"] / prv["impressions"] if prv["impressions"] else None
    return {
        "gsc_clicks": _kpi(cur["clicks"], prv["clicks"], "gsc", gsc_upd),
        "gsc_impressions": _kpi(cur["impressions"], prv["impressions"], "gsc", gsc_upd),
        "search_ctr": _kpi(ctr_c, ctr_p, "gsc", gsc_upd),
        "avg_position": _kpi(pos_cur, pos_prev, "gsc", gsc_upd),
        "ga4_sessions": _kpi(g_cur["sessions"], g_prev["sessions"], "ga4", ga4_upd),
        "active_users": _kpi(g_cur["activeUsers"], g_prev["activeUsers"], "ga4", ga4_upd),
        "organic_sessions": _kpi(g_cur["organicSessions"], g_prev["organicSessions"], "ga4", ga4_upd),
        "engagement_rate": _kpi(
            g_cur["engagedSessions"] / g_cur["sessions"] if g_cur["sessions"] else None,
            g_prev["engagedSessions"] / g_prev["sessions"] if g_prev["sessions"] else None,
            "ga4", ga4_upd),
        "bing_clicks": _kpi(b_cur["clicks"], b_prev["clicks"], "bing", bing_upd),
        "bing_impressions": _kpi(b_cur["impressions"], b_prev["impressions"], "bing", bing_upd),
        "bing_ctr": _kpi(
            b_cur["clicks"] / b_cur["impressions"] if b_cur["impressions"] else None,
            b_prev["clicks"] / b_prev["impressions"] if b_prev["impressions"] else None,
            "bing", bing_upd),
        "bing_position": _kpi(b_pos_cur, b_pos_prev, "bing", bing_upd),
        "yandex_clicks": _kpi(y_cur["clicks"], y_prev["clicks"], "yandex", yandex_upd),
        "yandex_impressions": _kpi(y_cur["impressions"], y_prev["impressions"], "yandex", yandex_upd),
        "yandex_ctr": _kpi(
            y_cur["clicks"] / y_cur["impressions"] if y_cur["impressions"] else None,
            y_prev["clicks"] / y_prev["impressions"] if y_prev["impressions"] else None,
            "yandex", yandex_upd),
        "yandex_position": _kpi(_yandex_weighted_position(db, sites, rng), _yandex_weighted_position(db, sites, prev), "yandex", yandex_upd),
        "cloudflare_visits": _kpi(c_cur["visits"], c_prev["visits"], "cloudflare", cf_upd),
        "cloudflare_requests": _kpi(c_cur["requests"], c_prev["requests"], "cloudflare", cf_upd),
        "cloudflare_page_views": _kpi(c_cur["pageViews"], c_prev["pageViews"], "cloudflare", cf_upd),
    }


SERIES = {
    "clicks": ("tr_daily_gsc_metrics", "clicks", "gsc"),
    "impressions": ("tr_daily_gsc_metrics", "impressions", "gsc"),
    "sessions": ("tr_daily_ga4_metrics", "sessions", "ga4"),
    "users": ("tr_daily_ga4_metrics", "active_users", "ga4"),
    "organic_sessions": ("tr_daily_ga4_metrics", "organic_sessions", "ga4"),
    "bing_clicks": ("tr_daily_bing_metrics", "clicks", "bing"),
    "bing_impressions": ("tr_daily_bing_metrics", "impressions", "bing"),
    "yandex_clicks": ("tr_daily_yandex_metrics", "clicks", "yandex"),
    "yandex_impressions": ("tr_daily_yandex_metrics", "impressions", "yandex"),
    "cloudflare_visits": ("tr_daily_cloudflare_metrics", "visits", "cloudflare"),
    "cloudflare_requests": ("tr_daily_cloudflare_metrics", "requests", "cloudflare"),
    "cloudflare_page_views": ("tr_daily_cloudflare_metrics", "page_views", "cloudflare"),
}


def timeseries(db: Session, website_ids: Optional[List[int]], metric: str, rng: Range) -> Dict[str, Any]:
    if metric not in SERIES:
        raise ValueError(f"unknown metric {metric}")
    table, col, source = SERIES[metric]
    sites = resolve_websites(db, website_ids)
    f, p = _site_filter(sites)
    rows = db.execute(text(f"""SELECT date, SUM({col}) v FROM {table}
        WHERE date BETWEEN :frm AND :to{f} GROUP BY date"""), {"frm": rng[0], "to": rng[1], **p}).all()
    by_date = {r[0]: r[1] for r in rows}
    return {"points": [{"date": d, "value": by_date.get(d, 0)} for d in each_day(rng[0], rng[1])],
            "source": source, "estimate": False}


def per_site_table(db: Session, rng: Range) -> List[Dict[str, Any]]:
    sites = db.execute(text("SELECT * FROM tr_websites ORDER BY domain")).mappings().all()
    out = []
    for s in sites:
        wid = s["id"]
        g, ga = _gsc_agg(db, [wid], rng), _ga4_agg(db, [wid], rng)
        pos = _gsc_weighted_position(db, [wid], rng)
        b, y, c = _bing_agg(db, [wid], rng), _yandex_agg(db, [wid], rng), _cloudflare_agg(db, [wid], rng)
        out.append({
            "id": wid, "domain": s["domain"], "displayName": s["display_name"],
            "active": bool(s["active"]), "isDemo": False, "lastSyncedAt": s["last_synced_at"],
            "clicks": g["clicks"], "impressions": g["impressions"],
            "ctr": g["clicks"] / g["impressions"] if g["impressions"] else None, "position": pos,
            "sessions": ga["sessions"], "organicSessions": ga["organicSessions"],
            "bingClicks": b["clicks"], "bingImpressions": b["impressions"],
            "yandexClicks": y["clicks"], "yandexImpressions": y["impressions"],
            "cloudflareVisits": c["visits"], "cloudflareRequests": c["requests"], "cloudflarePageViews": c["pageViews"],
        })
    return out


_SORT_COLS = ("clicks", "impressions", "ctr", "position")


def order_clause(key: str, sort: Optional[str], dir: Optional[str]) -> str:
    """Whitelisted ORDER BY for aggregated GSC tables; key is the text column (query or page)."""
    d = "ASC" if dir == "asc" else "DESC"
    if sort == key:
        return f"{key} COLLATE NOCASE {d}"
    if sort in _SORT_COLS:
        return f"{sort} IS NULL, {sort} {d}, {key} COLLATE NOCASE ASC"
    return "clicks DESC"


def top_queries(db: Session, website_ids: Optional[List[int]], rng: Range, limit: int, offset: int,
                search: Optional[str] = None, sort: Optional[str] = None, dir: Optional[str] = None) -> Dict[str, Any]:
    sites = resolve_websites(db, website_ids)
    f, p = _site_filter(sites)
    like = " AND query LIKE :q" if search else ""
    params = {"frm": rng[0], "to": rng[1], **p}
    if search:
        params["q"] = f"%{search}%"
    rows = db.execute(text(f"""SELECT query, SUM(clicks) clicks, SUM(impressions) impressions,
        CASE WHEN SUM(impressions) > 0 THEN CAST(SUM(clicks) AS REAL) / SUM(impressions) END ctr,
        CASE WHEN SUM(impressions) > 0 THEN SUM(position * impressions) * 1.0 / SUM(impressions) END position
        FROM tr_gsc_queries WHERE date BETWEEN :frm AND :to{f}{like}
        GROUP BY query ORDER BY {order_clause('query', sort, dir)} LIMIT :lim OFFSET :off"""),
        {**params, "lim": limit, "off": offset}).mappings().all()
    total = _one(db, f"SELECT COUNT(DISTINCT query) n FROM tr_gsc_queries WHERE date BETWEEN :frm AND :to{f}{like}", params)["n"]
    return {"rows": [dict(r) for r in rows], "total": total}


def top_pages(db: Session, website_ids: Optional[List[int]], rng: Range, limit: int, offset: int,
              sort: Optional[str] = None, dir: Optional[str] = None) -> Dict[str, Any]:
    sites = resolve_websites(db, website_ids)
    f, p = _site_filter(sites)
    params = {"frm": rng[0], "to": rng[1], **p}
    rows = db.execute(text(f"""SELECT page, SUM(clicks) clicks, SUM(impressions) impressions,
        CASE WHEN SUM(impressions) > 0 THEN CAST(SUM(clicks) AS REAL) / SUM(impressions) END ctr,
        CASE WHEN SUM(impressions) > 0 THEN SUM(position * impressions) * 1.0 / SUM(impressions) END position
        FROM tr_gsc_pages WHERE date BETWEEN :frm AND :to{f}
        GROUP BY page ORDER BY {order_clause('page', sort, dir)} LIMIT :lim OFFSET :off"""),
        {**params, "lim": limit, "off": offset}).mappings().all()
    total = _one(db, f"SELECT COUNT(DISTINCT page) n FROM tr_gsc_pages WHERE date BETWEEN :frm AND :to{f}", params)["n"]
    return {"rows": [dict(r) for r in rows], "total": total}


def dimension_table(db: Session, website_ids: Optional[List[int]], rng: Range, dim: str) -> List[Dict[str, Any]]:
    sites = resolve_websites(db, website_ids)
    f, p = _site_filter(sites)
    params = {"frm": rng[0], "to": rng[1], **p}
    if dim == "country":
        sql = f"""SELECT country dim, SUM(clicks) clicks, SUM(impressions) impressions
            FROM tr_gsc_countries WHERE date BETWEEN :frm AND :to{f} GROUP BY country ORDER BY clicks DESC LIMIT 50"""
    elif dim == "device":
        sql = f"""SELECT device dim, SUM(clicks) clicks, SUM(impressions) impressions
            FROM tr_gsc_devices WHERE date BETWEEN :frm AND :to{f} GROUP BY device ORDER BY clicks DESC"""
    else:
        sql = f"""SELECT channel_group dim, SUM(sessions) sessions, SUM(users) users, SUM(engaged_sessions) engaged_sessions
            FROM tr_ga4_channels WHERE date BETWEEN :frm AND :to{f} GROUP BY channel_group ORDER BY sessions DESC"""
    return [dict(r) for r in db.execute(text(sql), params).mappings().all()]


def cloudflare_daily(db: Session, website_ids: Optional[List[int]], rng: Range) -> List[Dict[str, Any]]:
    """Per-day Cloudflare edge totals. Nulls survive: outside retention stores null, never a fake zero."""
    sites = resolve_websites(db, website_ids)
    f, p = _site_filter(sites)
    return [dict(r) for r in db.execute(text(f"""SELECT date, SUM(requests) requests, SUM(visits) visits,
        SUM(page_views) pageViews, SUM(threats) threats
        FROM tr_daily_cloudflare_metrics WHERE date BETWEEN :frm AND :to{f} GROUP BY date ORDER BY date"""),
        {"frm": rng[0], "to": rng[1], **p}).mappings().all()]


def freshness(db: Session, website_ids: Optional[List[int]]) -> Dict[str, Optional[str]]:
    sites = resolve_websites(db, website_ids)
    return {
        "gsc": _last_updated(db, "tr_daily_gsc_metrics", sites),
        "ga4": _last_updated(db, "tr_daily_ga4_metrics", sites),
        "bing": _last_updated(db, "tr_daily_bing_metrics", sites),
        "yandex": _last_updated(db, "tr_daily_yandex_metrics", sites),
        "cloudflare": _last_updated(db, "tr_daily_cloudflare_metrics", sites),
    }

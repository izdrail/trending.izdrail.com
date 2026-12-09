"""Insights ported from trafic services/insights.ts: evidence-grounded, prioritised observations on
real data only. Rules always run and carry their figures. The AI (Trending's Ollama path) may only
reword the text, and its output is discarded unless every number in it already appears in the rules
text or figures. Demo rows and demo/inactive sites are never analysed.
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
from app.traffic.services.metrics import pct_change

SEV_RANK = {"high": 0, "medium": 1, "low": 2}
STALE_SYNC_DAYS = 3


def expected_ctr(position: float) -> float:
    """Rough expected CTR for an average organic position (used only to flag clear under-performance)."""
    if position <= 1.5:
        return 0.25
    if position <= 3:
        return 0.10
    if position <= 5:
        return 0.05
    if position <= 10:
        return 0.02
    return 0.005


def _query_agg(db: Session, website_id: int, r: Range) -> Dict[str, dict]:
    rows = db.execute(text("""SELECT query, SUM(clicks) clicks, SUM(impressions) impressions,
        SUM(position * impressions) * 1.0 / SUM(impressions) position
        FROM tr_gsc_queries WHERE website_id = :wid AND date BETWEEN :frm AND :to AND source <> 'demo'
        GROUP BY query HAVING SUM(impressions) > 0"""), {"wid": website_id, "frm": r[0], "to": r[1]}).mappings().all()
    return {q["query"]: {"query": q["query"], "clicks": float(q["clicks"]), "impressions": float(q["impressions"]),
                         "position": float(q["position"])} for q in rows}


def _pct(n: float) -> str:
    return f"{n * 100:.2f}%"

def _qmove(m: Dict[str, Any]) -> str:
    return '"%s" (%+.0f)' % (m["q"], m["d"])


def _qpos(q: Dict[str, Any]) -> str:
    return '"%s" (position %.1f, %.0f impressions)' % (q["query"], q["position"], q["impressions"])


def _qctr(q: Dict[str, Any]) -> str:
    return '"%s" (position %.1f, CTR %s, %.0f impressions)' % (q["query"], q["position"], _pct(q["ctr"]), q["impressions"])




def _days_ago(iso: Optional[str], now: datetime) -> Optional[int]:
    if not iso:
        return None
    s = iso if "T" in iso else iso.replace(" ", "T") + "Z"
    try:
        then = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=timezone.utc)
    return int((now - then).total_seconds() // 86400)


def rule_based_evidence(db: Session, rng: Range, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """Deterministic rules over stored data. Every claim carries its figures."""
    now = now or datetime.now(timezone.utc)
    prev = previous_range(rng)
    out: List[Dict[str, Any]] = []
    sites = db.execute(text("""SELECT id, domain, display_name, last_synced_at FROM tr_websites
        WHERE active = 1 ORDER BY domain""")).mappings().all()

    for s in sites:
        name = s["domain"]
        perf = f"/performance?websites={s['id']}"
        kw = f"/keywords?websites={s['id']}"
        maps = {r[0] for r in db.execute(text("SELECT provider FROM tr_website_provider_mappings WHERE website_id = :wid"),
                                         {"wid": s["id"]}).all()}

        # ---- Setup gaps ----
        if "gsc" not in maps:
            out.append({"websiteId": s["id"], "kind": "setup", "severity": "medium", "title": f"{name}: no Search Console property mapped",
                        "body": f"{name} has no Search Console mapping, so no search data is collected. Map it on the Websites page if the domain is verified in Search Console.",
                        "metric": "mapping", "figures": {"provider": "gsc"}, "confidence": "observed", "link": "/websites"})
        if "ga4" not in maps:
            out.append({"websiteId": s["id"], "kind": "setup", "severity": "low", "title": f"{name}: no GA4 property mapped",
                        "body": f"{name} has no GA4 mapping, so sessions, engagement and bot checks are unavailable. Map an existing property or create one.",
                        "metric": "mapping", "figures": {"provider": "ga4"}, "confidence": "observed", "link": "/websites"})
        if maps:
            age = _days_ago(s["last_synced_at"], now)
            if age is None or age >= STALE_SYNC_DAYS:
                out.append({"websiteId": s["id"], "kind": "setup", "severity": "low" if age is None else "medium",
                            "title": f"{name}: never synced" if age is None else f"{name}: data is {age} days old",
                            "body": f"{name} is mapped but has not completed a sync yet. Historical import may still be running." if age is None
                            else f"The last successful sync for {name} was {age} days ago, so the numbers below may be out of date. Check the Integrations page for failed jobs.",
                            "metric": "sync_freshness", "figures": {"lastSyncedAt": s["last_synced_at"], "ageDays": age},
                            "confidence": "observed", "link": "/integrations"})

        # ---- Search Console ----
        cur, prv = _query_agg(db, s["id"], rng), _query_agg(db, s["id"], prev)
        tc = {"c": sum(q["clicks"] for q in cur.values()), "i": sum(q["impressions"] for q in cur.values())}
        tp = {"c": sum(q["clicks"] for q in prv.values()), "i": sum(q["impressions"] for q in prv.values())}

        if tc["i"] > 0 and tp["i"] > 0:
            chg = pct_change(tc["c"], tp["c"])
            if chg is not None and abs(chg) >= 20 and max(tc["c"], tp["c"]) >= 20:
                deltas = [{"q": p["query"], "d": (cur.get(p["query"], {}).get("clicks", 0) or 0) - p["clicks"]} for p in prv.values()]
                movers = sorted((x for x in deltas if x["d"] < 0), key=lambda x: x["d"])[:3] if chg < 0 \
                    else sorted((x for x in deltas if x["d"] > 0), key=lambda x: -x["d"])[:3]
                out.append({"websiteId": s["id"], "kind": "anomaly" if chg < 0 else "trend",
                            "severity": "high" if chg <= -50 else "medium" if chg < 0 else "low",
                            "title": f"{name}: search clicks {'down' if chg < 0 else 'up'} {abs(chg):.0f}%",
                            "body": f"Search Console clicks went from {tp['c']:.0f} to {tc['c']:.0f} ({prev[0]}..{prev[1]} vs {rng[0]}..{rng[1]})."
                            + (f" Biggest {'losses' if chg < 0 else 'gains'}: {'; '.join(_qmove(m) for m in movers)}." if movers else ""),
                            "metric": "clicks", "figures": {"current": tc["c"], "previous": tp["c"], "pct": round(chg, 1),
                                                            "queries": [{"query": m["q"], "change": m["d"]} for m in movers]},
                            "confidence": "observed", "link": perf})
            moves = [{"q": q["query"], "from": prv[q["query"]]["position"], "to": q["position"],
                      "d": prv[q["query"]]["position"] - q["position"]}
                     for q in cur.values() if q["impressions"] >= 30 and prv.get(q["query"], {}).get("impressions", 0) >= 30]
            gains = sorted((m for m in moves if m["d"] >= 3), key=lambda m: -m["d"])[:3]
            drops = sorted((m for m in moves if m["d"] <= -3), key=lambda m: m["d"])[:3]

            def _fmt(m):
                return f"\"{m['q']}\" {m['from']:.1f} to {m['to']:.1f}"
            if gains:
                out.append({"websiteId": s["id"], "kind": "trend", "severity": "low",
                            "title": f"{name}: {len(gains)} {'query gained' if len(gains) == 1 else 'queries gained'} 3+ positions",
                            "body": f"Ranking improved for {'; '.join(_fmt(m) for m in gains)}.", "metric": "position",
                            "figures": {"queries": [{"query": m["q"], "from": round(m["from"], 1), "to": round(m["to"], 1)} for m in gains]},
                            "confidence": "observed", "link": kw})
            if drops:
                out.append({"websiteId": s["id"], "kind": "anomaly", "severity": "medium",
                            "title": f"{name}: {len(drops)} {'query lost' if len(drops) == 1 else 'queries lost'} 3+ positions",
                            "body": f"Ranking worsened for {'; '.join(_fmt(m) for m in drops)}. Check the matching pages for changes, redirects or lost links.",
                            "metric": "position",
                            "figures": {"queries": [{"query": m["q"], "from": round(m["from"], 1), "to": round(m["to"], 1)} for m in drops]},
                            "confidence": "observed", "link": kw})

        if tc["i"] > 0:
            opp = sorted((q for q in cur.values() if 10 < q["position"] <= 20 and q["impressions"] >= 50),
                         key=lambda q: -q["impressions"])
            if len(opp) >= 2:
                top = opp[:5]
                out.append({"websiteId": s["id"], "kind": "opportunity",
                            "severity": "medium" if opp[0]["impressions"] >= 1000 else "low",
                            "title": f"{name}: {len(opp)} queries on page 2 with real demand",
                            "body": f"Closest to page 1 by demand: {'; '.join(_qpos(q) for q in top)}. A content or internal-link push on these pages is the cheapest traffic gain.",
                            "metric": "position", "figures": {"count": len(opp), "queries": [
                                {"query": q["query"], "position": round(q["position"], 1), "impressions": q["impressions"]} for q in top]},
                            "confidence": "observed", "link": kw})
            weak = sorted(({"query": q["query"], "position": q["position"], "impressions": q["impressions"],
                            "missed": round(q["impressions"] * expected_ctr(q["position"]) - q["clicks"]),
                            "ctr": q["clicks"] / q["impressions"]}
                           for q in cur.values() if q["position"] <= 10 and q["impressions"] >= 200
                           and q["clicks"] / q["impressions"] < expected_ctr(q["position"]) * 0.4
                           and round(q["impressions"] * expected_ctr(q["position"]) - q["clicks"]) >= 10),
                          key=lambda q: -q["missed"])[:3]
            if weak:
                out.append({"websiteId": s["id"], "kind": "opportunity", "severity": "medium",
                            "title": f"{name}: low CTR on {len(weak)} top-10 {'query' if len(weak) == 1 else 'queries'}",
                            "body": f"These rank in the top 10 but get far fewer clicks than expected: {'; '.join(_qctr(q) for q in weak)}. Rewrite the title and meta description for these pages.",
                            "metric": "ctr", "figures": {"queries": [
                                {"query": q["query"], "position": round(q["position"], 1), "ctr": round(q["ctr"], 4), "impressions": q["impressions"]} for q in weak]},
                            "confidence": "likely", "link": perf})
        elif "gsc" in maps and s["last_synced_at"]:
            out.append({"websiteId": s["id"], "kind": "summary", "severity": "low", "title": f"{name}: no search data in range",
                        "body": f"No Search Console data is stored for {rng[0]}..{rng[1]}. New or very low-traffic sites often show nothing yet.",
                        "metric": "impressions", "figures": {"from": rng[0], "to": rng[1]}, "confidence": "insufficient-data", "link": "/websites"})

        # ---- GA4: bot-like direct traffic ----
        ch = db.execute(text("""SELECT channel_group g, SUM(sessions) s, SUM(users) u, SUM(engaged_sessions) e FROM tr_ga4_channels
            WHERE website_id = :wid AND date BETWEEN :frm AND :to AND source <> 'demo' GROUP BY channel_group"""),
            {"wid": s["id"], "frm": rng[0], "to": rng[1]}).mappings().all()
        total_s = sum(float(c["s"]) for c in ch)
        direct = next((c for c in ch if str(c["g"]).lower() == "direct"), None)
        if direct and float(direct["s"]) >= 200 and total_s > 0:
            ds = float(direct["s"])
            eng, share, per_user = float(direct["e"]) / ds, ds / total_s, float(direct["u"]) / ds
            if share >= 0.6 and eng < 0.05 and per_user >= 0.9:
                out.append({"websiteId": s["id"], "kind": "anomaly", "severity": "high" if ds >= 1000 else "medium",
                            "title": f"{name}: bot-like direct traffic ({ds:.0f} sessions)",
                            "body": f"{ds:.0f} of {total_s:.0f} GA4 sessions ({share * 100:.0f}%) are Direct, with a different user for almost every session and only {eng * 100:.1f}% engaged. That pattern points to scripted traffic, not people. It inflates sessions and drags engagement down. Filter it in GA4 or exclude this site from session rollups.",
                            "metric": "sessions", "figures": {"directSessions": ds, "totalSessions": total_s, "directShare": round(share, 3),
                                                              "engagedShare": round(eng, 4), "usersPerSession": round(per_user, 2)},
                            "confidence": "likely", "link": perf})

        # ---- Bing ----
        def _engine_sum(table, r):
            row = db.execute(text(f"""SELECT SUM(clicks) c, SUM(impressions) i FROM {table}
                WHERE website_id = :wid AND date BETWEEN :frm AND :to AND source <> 'demo'"""),
                {"wid": s["id"], "frm": r[0], "to": r[1]}).mappings().one()
            return {"c": row["c"], "i": row["i"]}

        bc, bp = _engine_sum("tr_daily_bing_metrics", rng), _engine_sum("tr_daily_bing_metrics", prev)
        if bc["i"] and bp["i"] and max(bc["c"] or 0, bp["c"] or 0) >= 20:
            b_change = pct_change(bc["c"] or 0, bp["c"] or 0)
            if b_change is not None and abs(b_change) >= 25:
                out.append({"websiteId": s["id"], "kind": "trend", "severity": "medium" if b_change <= -50 else "low",
                            "title": f"{name}: Bing clicks {'down' if b_change < 0 else 'up'} {abs(b_change):.0f}%",
                            "body": f"Bing Webmaster clicks went from {bp['c']} to {bc['c']} ({prev[0]}..{prev[1]} vs {rng[0]}..{rng[1]}).",
                            "metric": "bing_clicks", "figures": {"current": bc["c"], "previous": bp["c"], "pct": round(b_change, 1)},
                            "confidence": "observed", "link": perf})

        # ---- Yandex ----
        yc, yp = _engine_sum("tr_daily_yandex_metrics", rng), _engine_sum("tr_daily_yandex_metrics", prev)
        if yc["i"] and yp["i"] and max(yc["c"] or 0, yp["c"] or 0) >= 20:
            y_change = pct_change(yc["c"] or 0, yp["c"] or 0)
            if y_change is not None and abs(y_change) >= 25:
                def _yq(r):
                    return {x["query"]: float(x["c"]) for x in db.execute(text("""SELECT query, SUM(clicks) c FROM tr_yandex_queries
                        WHERE website_id = :wid AND date BETWEEN :frm AND :to AND source <> 'demo' GROUP BY query"""),
                        {"wid": s["id"], "frm": r[0], "to": r[1]}).mappings().all()}
                cq, pq = _yq(rng), _yq(prev)
                deltas = [{"q": q, "d": cq.get(q, 0) - pq.get(q, 0)} for q in set(cq) | set(pq)]
                movers = sorted((x for x in deltas if x["d"] < 0), key=lambda x: x["d"])[:3] if y_change < 0 \
                    else sorted((x for x in deltas if x["d"] > 0), key=lambda x: -x["d"])[:3]
                out.append({"websiteId": s["id"], "kind": "trend", "severity": "medium" if y_change <= -50 else "low",
                            "title": f"{name}: Yandex clicks {'down' if y_change < 0 else 'up'} {abs(y_change):.0f}%",
                            "body": f"Yandex Webmaster clicks went from {yp['c']} to {yc['c']} ({prev[0]}..{prev[1]} vs {rng[0]}..{rng[1]})."
                            + (f" Biggest {'losses' if y_change < 0 else 'gains'}: {'; '.join(_qmove(m) for m in movers)}." if movers else ""),
                            "metric": "yandex_clicks", "figures": {"current": yc["c"], "previous": yp["c"], "pct": round(y_change, 1),
                                                                  "queries": [{"query": m["q"], "change": m["d"]} for m in movers]},
                            "confidence": "observed", "link": perf})

        # Yandex site problems (fatal and critical only).
        ys = db.execute(text("SELECT sqi, searchable_pages sp, excluded_pages ep, problems_json pj FROM tr_yandex_host_summary WHERE website_id = :wid"),
                        {"wid": s["id"]}).mappings().first()
        if ys:
            try:
                probs = json.loads(ys["pj"]) or {}
            except (json.JSONDecodeError, TypeError):
                probs = {}
            fatal = float(probs.get("FATAL", probs.get("fatal", 0)) or 0)
            critical = float(probs.get("CRITICAL", probs.get("critical", 0)) or 0)
            if fatal + critical > 0:
                n = int(fatal or critical)
                out.append({"websiteId": s["id"], "kind": "setup", "severity": "high" if fatal > 0 else "medium",
                            "title": f"{name}: Yandex Webmaster reports {f'{fatal:.0f} fatal' if fatal > 0 else f'{critical:.0f} critical'} site problem{'' if n == 1 else 's'}",
                            "body": f"Yandex Webmaster lists {fatal:.0f} fatal and {critical:.0f} critical problems for {name}; {ys['sp']} pages are in search and {ys['ep']} are excluded. Open Yandex Webmaster diagnostics for the details.",
                            "metric": "yandex_problems", "figures": {"fatal": fatal, "critical": critical, "searchablePages": ys["sp"],
                                                                    "excludedPages": ys["ep"], "sqi": ys["sqi"]},
                            "confidence": "observed", "link": "/integrations"})

        # ---- Cloudflare (edge) ----
        def _cf(r):
            row = db.execute(text("""SELECT SUM(visits) v, SUM(threats) t FROM tr_daily_cloudflare_metrics
                WHERE website_id = :wid AND date BETWEEN :frm AND :to"""), {"wid": s["id"], "frm": r[0], "to": r[1]}).mappings().one()
            return {"v": row["v"], "t": row["t"]}

        cc, cpp = _cf(rng), _cf(prev)
        if cc["v"] is not None and cpp["v"] is not None and max(cc["v"], cpp["v"]) >= 20:
            c_change = pct_change(cc["v"], cpp["v"])
            if c_change is not None and abs(c_change) >= 25:
                out.append({"websiteId": s["id"], "kind": "trend", "severity": "medium" if c_change <= -50 else "low",
                            "title": f"{name}: Cloudflare edge visits {'down' if c_change < 0 else 'up'} {abs(c_change):.0f}%",
                            "body": f"Cloudflare edge visits went from {cpp['v']} to {cc['v']} ({prev[0]}..{prev[1]} vs {rng[0]}..{rng[1]}). Edge visits are measured at the CDN and include bots, so they are not comparable to GA4 sessions.",
                            "metric": "cloudflare_visits", "figures": {"current": cc["v"], "previous": cpp["v"], "pct": round(c_change, 1)},
                            "confidence": "observed", "link": perf})
        if cc["v"] is not None and cc["v"] >= 100 and "ga4" in maps:
            g = db.execute(text("""SELECT SUM(sessions) s FROM tr_daily_ga4_metrics
                WHERE website_id = :wid AND date BETWEEN :frm AND :to AND source <> 'demo'"""),
                {"wid": s["id"], "frm": rng[0], "to": rng[1]}).mappings().one()
            gs = float(g["s"] or 0)
            if gs > 0 and cc["v"] >= gs * 3:
                out.append({"websiteId": s["id"], "kind": "correlation", "severity": "low",
                            "title": f"{name}: Cloudflare sees {cc['v']} edge visits vs {gs:.0f} GA4 sessions",
                            "body": f"Cloudflare counted {cc['v']} edge visits in {rng[0]}..{rng[1]}, {cc['v'] / gs:.1f}x the {gs:.0f} sessions GA4 recorded. A gap this large usually means ad-blockers or a missing GA4 tag, bot traffic GA4 filters out, or both. The bot-like direct traffic check can tell them apart.",
                            "metric": "cloudflare_visits", "figures": {"edgeVisits": cc["v"], "ga4Sessions": gs, "ratio": round(cc["v"] / gs, 2)},
                            "confidence": "likely", "link": perf})
        if cc["t"] is not None and cc["t"] >= 100:
            out.append({"websiteId": s["id"], "kind": "anomaly", "severity": "medium" if cc["t"] >= 1000 else "low",
                        "title": f"{name}: Cloudflare flagged {cc['t']} threats",
                        "body": f"Cloudflare's security layer flagged {cc['t']} requests to {name} in {rng[0]}..{rng[1]}. Threats are counted in edge request totals but are not people. Check Security events in the Cloudflare dashboard if the number is unusual.",
                        "metric": "cloudflare_threats", "figures": {"threats": cc["t"]}, "confidence": "observed", "link": "/integrations"})

    return sorted(out, key=lambda e: SEV_RANK[e["severity"]])


_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _grab(t: str) -> List[str]:
    return _NUM_RE.findall(re.sub(r"(\d),(?=\d{3})", r"\1", t))


def ungrounded_numbers(text: str, allowed: str) -> List[str]:
    """Numbers in text that do not appear in allowed (commas ignored, 0-2 ignored)."""
    ok = set(_grab(allowed))
    return [n for n in _grab(text) if n not in ok and n not in ("0", "1", "2")]


def clean_ai_text(raw: str) -> str:
    """Strip chatty wrappers a small model adds: lead-ins, bullets, bold, quotes."""
    t = raw.replace("\r", "").strip()
    lines = [l.strip() for l in t.split("\n") if l.strip()]
    while len(lines) > 1 and re.match(r"^(here(?:'|\u2019)?s|here is|here are|sure|certainly|okay|ok|rewritten|revised|rewrite)\b", lines[0], re.I) \
            and (re.search(r":\s*$", lines[0]) or re.search(r"rewrit|version|finding|requirements", lines[0], re.I)):
        lines.pop(0)
    t = " ".join(re.sub(r"^\d+[.)]\s+", "", re.sub(r"^[*•\-]+\s+", "", l)) for l in lines)
    return re.sub(r"\s+", " ", re.sub(r'^["\u201c\u201d\']+|["\u201c\u201d\']+$', "", t.replace("**", "").replace("__", "").replace("`", ""))).strip()


CAUSE_WORDS = re.compile(r"\b(because|due to|caused|causes|cause of|result of|thanks to|driven by|attributed|likely from|coming from|originat\w*|bots?|crawlers?|spiders?|campaigns?|algorithms?|penalt\w*|competitors?|seasonal\w*|holidays?|redesign\w*|migrat\w*|outages?|spam\w*|attacks?|hack\w*|google|bing|yandex|facebook|twitter|linkedin)\b", re.I)


def _stem(w: str) -> str:
    return re.sub(r"(?:ing|ed|es|s)$", "", w.lower())


def ungrounded_claims(text: str, allowed: str) -> List[str]:
    """Words in text that the rules text does not contain and that name a cause, source or entity."""
    have = {_stem(w) for w in re.findall(r"[a-z0-9][a-z0-9.-]*", allowed.lower())}
    low = allowed.lower()
    bad = set()
    for m in CAUSE_WORDS.finditer(text):
        if m.group(0).lower() not in low and _stem(m.group(0)) not in have:
            bad.add(m.group(0).lower())
    for sent in re.split(r"(?<=[.!?])\s+", text):
        for w in sent.split()[1:]:
            c = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9.-]+$", "", w)
            if re.match(r"^[A-Z][A-Za-z0-9-]*$", c) and _stem(c) not in have:
                bad.add(c.lower())
    for d in re.findall(r"\b[a-z0-9-]+\.[a-z]{2,}\b", text, re.I):
        if d.lower() not in low:
            bad.add(d.lower())
    if re.search(r"\b(rewritten|rewrite|as requested|your requirements|here(?:'|\u2019)?s)\b", text, re.I):
        bad.add("meta-text")
    return sorted(bad)


def accept_ai_wording(raw: Optional[str], allowed: str) -> Optional[str]:
    """Returns the cleaned AI wording when it is safe to store, else None (use the rules text)."""
    if not raw:
        return None
    ai = clean_ai_text(raw)
    if len(ai) <= 20 or len(ai) >= 900:
        return None
    if ungrounded_numbers(ai, allowed) or ungrounded_claims(ai, allowed):
        return None
    return ai


def _store_insight(db: Session, e: Dict[str, Any], source: str, snapshot_ref: str) -> None:
    db.execute(text("""INSERT INTO tr_insights (website_id, kind, severity, title, body, metric, comparison, figures, confidence, source, link, snapshot_ref, created_at)
        VALUES (:wid, :kind, :sev, :title, :body, :metric, :cmp, :fig, :conf, :src, :link, :snap, :now)"""),
        {"wid": e["websiteId"], "kind": e["kind"], "sev": e["severity"], "title": e["title"], "body": e["body"],
         "metric": e["metric"], "cmp": snapshot_ref, "fig": json.dumps(e["figures"]), "conf": e["confidence"],
         "src": source, "link": e["link"], "snap": snapshot_ref, "now": datetime.now(timezone.utc)})


async def _try_complete(prompt: str) -> Optional[str]:
    """Trending's Ollama path; None when the AI is unavailable (rules text stands)."""
    from app.ai.client import AIUnavailable, get_client, strip_thinking
    try:
        return strip_thinking(await get_client().chat(
            "You are an SEO analyst. Rewrite the finding as two short, specific, actionable sentences. "
            "Use ONLY the numbers and names given, never invent numbers, causes, sources or names. "
            "Reply with the two sentences only, no introduction, no bullets.", prompt))
    except Exception:
        return None


def generate_insights(db: Session, rng: Range, use_ai: bool,
                      complete: Optional[Callable[[str], Any]] = None) -> int:
    """Replace all insights with a fresh run: rules first, then optional AI wording for high/medium items."""
    evidence = rule_based_evidence(db, rng)
    prev = previous_range(rng)
    snapshot_ref = f"{rng[0]}..{rng[1]} vs {prev[0]}..{prev[1]}"
    finals = []
    ai_calls = 0
    for e in evidence:
        body, source = e["body"], "rules"
        if use_ai and e["severity"] != "low" and ai_calls < 20:
            ai_calls += 1
            prompt = f"Title: {e['title']}\nFigures: {json.dumps(e['figures'])}\nDraft: {e['body']}"
            raw = (complete or _try_complete)(prompt)
            if asyncio.iscoroutine(raw):
                raw = asyncio.run(raw)
            ai = accept_ai_wording(raw, f"{e['title']} {e['body']} {json.dumps(e['figures'])}")
            if ai:
                body, source = ai, "ai"
        finals.append({"e": {**e, "body": body}, "source": source})
    db.execute(text("DELETE FROM tr_insights"))
    for f in finals:
        _store_insight(db, f["e"], f["source"], snapshot_ref)
    db.commit()
    return len(finals)


def list_insights(db: Session, website_id: Optional[int], limit: int, offset: int) -> Dict[str, Any]:
    clause = " WHERE (i.website_id = :wid OR i.website_id IS NULL)" if website_id else ""
    params = {"wid": website_id} if website_id else {}
    total = db.execute(text(f"SELECT COUNT(*) n FROM tr_insights i{clause}"), params).scalar()
    rows = [dict(r) for r in db.execute(text(f"""SELECT i.*, w.domain website_domain, w.display_name website_name
        FROM tr_insights i LEFT JOIN tr_websites w ON w.id = i.website_id
        {clause} ORDER BY CASE i.severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, i.id
        LIMIT :lim OFFSET :off"""), {**params, "lim": limit, "off": offset}).mappings().all()]
    return {"rows": rows, "total": total}

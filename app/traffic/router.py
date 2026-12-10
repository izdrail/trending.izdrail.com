"""Traffic router skeleton (step 1): section status, websites CRUD + provider
mappings, recent sync jobs. Auth is the app's session middleware (open prefixes
are /api/auth/ and static assets only), so everything here is behind the login.
Metrics/keywords/insights/etc. land with their services in step 4."""
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.traffic import models as m
from app.traffic import schemas as s

router = APIRouter(prefix="/api/v2/traffic", tags=["traffic"])

PROVIDERS = ("gsc", "ga4", "bing", "yandex", "cloudflare")


def _now():
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_website(db: Session, website_id: int) -> m.TrWebsite:
    w = db.get(m.TrWebsite, website_id)
    if w is None:
        raise HTTPException(404, "website not found")
    return w


@router.get("/status")
def status(db: Session = Depends(get_db)):
    connections = {c.provider: c.status for c in db.query(m.TrProviderConnection).all()}
    return {
        "section": "traffic",
        "providers": {p: connections.get(p, "unconfigured") for p in PROVIDERS},
        "websites": db.query(m.TrWebsite).count(),
        "generated_at": _now(),
    }


@router.get("/websites", response_model=List[s.WebsiteOut])
def list_websites(db: Session = Depends(get_db)):
    sites = db.query(m.TrWebsite).order_by(m.TrWebsite.domain).all()
    # The Websites table shows one "provider: external_id" line per mapping; without this the column was always empty.
    rows = db.query(m.TrWebsiteProviderMapping).order_by(m.TrWebsiteProviderMapping.provider).all()
    by_site: dict = {}
    for r in rows:
        by_site.setdefault(r.website_id, []).append(f"{r.provider}: {r.external_id}")
    out = []
    for w in sites:
        d = s.WebsiteOut.model_validate(w)
        d.mappings = " | ".join(by_site.get(w.id, [])) or None
        out.append(d)
    return out


@router.post("/websites", response_model=s.WebsiteOut, status_code=201)
def add_website(body: s.WebsiteIn, db: Session = Depends(get_db)):
    domain = body.domain.strip().lower()
    if not domain:
        raise HTTPException(400, "domain is required")
    if m.is_excluded_domain(domain):
        raise HTTPException(400, "domain is excluded from tracking")
    if db.query(m.TrWebsite).filter_by(domain=domain).first():
        raise HTTPException(409, "website already exists")
    w = m.TrWebsite(domain=domain, display_name=(body.display_name or domain).strip())
    db.add(w)
    db.commit()
    db.refresh(w)
    return w


@router.patch("/websites/{website_id}", response_model=s.WebsiteOut)
def update_website(website_id: int, body: s.WebsitePatch, db: Session = Depends(get_db)):
    w = _get_website(db, website_id)
    if body.display_name is not None:
        w.display_name = body.display_name.strip() or w.display_name
    if body.active is not None:
        w.active = 1 if body.active else 0
    if body.sync_enabled is not None:
        w.sync_enabled = 1 if body.sync_enabled else 0
    db.commit()
    db.refresh(w)
    return w


@router.put("/websites/{website_id}/mapping")
def set_mapping(website_id: int, body: s.WebsiteMappingIn, db: Session = Depends(get_db)):
    w = _get_website(db, website_id)
    mapping = {p: getattr(body, p) for p in PROVIDERS if getattr(body, p)}
    if not mapping:
        raise HTTPException(400, "at least one provider mapping is required")
    for provider, external_id in mapping.items():
        row = db.query(m.TrWebsiteProviderMapping).filter_by(website_id=w.id, provider=provider).first()
        if row is None:
            db.add(m.TrWebsiteProviderMapping(website_id=w.id, provider=provider, external_id=external_id))
        else:
            row.external_id = external_id
    db.commit()
    return {"website_id": w.id, "mapping": mapping}


@router.get("/sync/jobs", response_model=List[s.SyncJobOut])
def sync_jobs(limit: int = 50, provider: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(m.TrSyncJob)
    if provider:
        q = q.filter(m.TrSyncJob.provider == provider)
    return q.order_by(m.TrSyncJob.id.desc()).limit(min(limit, 200)).all()


# ---------- Step 4: metrics, keywords, insights, content ideas, alerts, IndexNow, search, exports ----------
# Query parsing mirrors trafic routes/helpers.ts (same defaults, same fallbacks).

from datetime import date as _date

from fastapi import Query, Request
from fastapi.responses import PlainTextResponse, Response

from app.ai.config import ai_settings
from app.traffic import dates as d
from app.traffic.services import alerts as alerts_svc
from app.traffic.services import content_ideas as ideas_svc
from app.traffic.services import exports as exports_svc
from app.traffic.services import indexnow as indexnow_svc
from app.traffic.services import insights as insights_svc
from app.traffic.services import keywords as keywords_svc
from app.traffic.services import metrics as metrics_svc
from app.traffic.services.search import global_search


def _parse_range(preset: Optional[str], frm: Optional[str], to: Optional[str]) -> d.Range:
    if preset:
        r = d.preset_range(preset)
        if r:
            return r
    if frm and to and d.is_day(frm) and d.is_day(to) and frm <= to:
        return (frm, to)
    return d.preset_range("last-28")


def _parse_compare(mode: Optional[str], cfrm: Optional[str], cto: Optional[str], rng: d.Range):
    mode = mode or "previous"
    if mode == "year":
        return {"mode": mode, "range": d.year_ago_range(rng)}
    if mode == "custom" and cfrm and cto and d.is_day(cfrm) and d.is_day(cto) and cfrm <= cto:
        return {"mode": mode, "range": (cfrm, cto)}
    return {"mode": "previous", "range": d.previous_range(rng)}


def _parse_website_ids(raw: Optional[str]) -> Optional[List[int]]:
    if not raw or raw == "all":
        return None
    ids = [int(s) for s in raw.split(",") if s.strip().isdigit() and int(s) > 0]
    return ids or None


def _parse_page(page: int, page_size: int):
    return max(1, page or 1), min(200, max(10, page_size or 50))


@router.get("/metrics/overview")
def metrics_overview(preset: Optional[str] = None, websites: Optional[str] = None,
                     compare: Optional[str] = None, compare_from: Optional[str] = None,
                     compare_to: Optional[str] = None,
                     from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                     db: Session = Depends(get_db)):
    rng = _parse_range(preset, from_, to)
    cmp_ = _parse_compare(compare, compare_from, compare_to, rng)
    wids = _parse_website_ids(websites)
    return {"range": rng, "comparison": cmp_,
            "kpis": metrics_svc.overview(db, wids, rng, cmp_["range"]),
            "freshness": metrics_svc.freshness(db, wids), "demoMode": False}


@router.get("/metrics/timeseries")
def metrics_timeseries(metric: str = "clicks", preset: Optional[str] = None, websites: Optional[str] = None,
                       compare: Optional[str] = None, compare_from: Optional[str] = None,
                       compare_to: Optional[str] = None,
                       from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                       db: Session = Depends(get_db)):
    rng = _parse_range(preset, from_, to)
    wids = _parse_website_ids(websites)
    try:
        series = metrics_svc.timeseries(db, wids, metric, rng)
    except ValueError as e:
        raise HTTPException(400, str(e))
    cmp_ = _parse_compare(compare, compare_from, compare_to, rng)
    prev = metrics_svc.timeseries(db, wids, metric, cmp_["range"])
    return {"metric": metric, "range": rng, **series,
            "comparison": {"mode": cmp_["mode"], "range": cmp_["range"], "points": prev["points"]}}


@router.get("/metrics/sites")
def metrics_sites(preset: Optional[str] = None, from_: Optional[str] = Query(None, alias="from"),
                  to: Optional[str] = None, db: Session = Depends(get_db)):
    return {"rows": metrics_svc.per_site_table(db, _parse_range(preset, from_, to))}


@router.get("/performance/queries")
def performance_queries(preset: Optional[str] = None, websites: Optional[str] = None,
                        q: Optional[str] = None, sort: Optional[str] = None, dir: Optional[str] = None,
                        page: int = 1, pageSize: int = 50,
                        from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                        db: Session = Depends(get_db)):
    page, page_size = _parse_page(page, pageSize)
    return metrics_svc.top_queries(db, _parse_website_ids(websites), _parse_range(preset, from_, to),
                                   page_size, (page - 1) * page_size, q, sort, dir)


@router.get("/performance/pages")
def performance_pages(preset: Optional[str] = None, websites: Optional[str] = None,
                      sort: Optional[str] = None, dir: Optional[str] = None,
                      page: int = 1, pageSize: int = 50,
                      from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                      db: Session = Depends(get_db)):
    page, page_size = _parse_page(page, pageSize)
    return metrics_svc.top_pages(db, _parse_website_ids(websites), _parse_range(preset, from_, to),
                                 page_size, (page - 1) * page_size, sort, dir)


@router.get("/performance/dimension/{dim}")
def performance_dimension(dim: str, preset: Optional[str] = None, websites: Optional[str] = None,
                          from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                          db: Session = Depends(get_db)):
    if dim not in ("country", "device", "channel"):
        raise HTTPException(400, "dim must be country|device|channel")
    return {"rows": metrics_svc.dimension_table(db, _parse_website_ids(websites), _parse_range(preset, from_, to), dim)}


@router.get("/performance/cloudflare")
def performance_cloudflare(preset: Optional[str] = None, websites: Optional[str] = None,
                           from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                           db: Session = Depends(get_db)):
    return {"rows": metrics_svc.cloudflare_daily(db, _parse_website_ids(websites), _parse_range(preset, from_, to))}


@router.get("/keywords")
def keywords_table(websites: Optional[str] = None, q: Optional[str] = None,
                   sort: Optional[str] = None, dir: Optional[str] = None,
                   page: int = 1, pageSize: int = 50, db: Session = Depends(get_db)):
    return keywords_svc.keyword_table(db, _parse_website_ids(websites), search=q, sort=sort,
                                      dir="asc" if dir == "asc" else "desc", page=page, page_size=pageSize)


@router.get("/keywords/movements")
def keywords_movements(websites: Optional[str] = None, db: Session = Depends(get_db)):
    return {"rows": keywords_svc.movements(db, _parse_website_ids(websites))}


@router.get("/keywords/opportunities")
def keywords_opportunities(websites: Optional[str] = None, db: Session = Depends(get_db)):
    return {"rows": keywords_svc.opportunities(db, _parse_website_ids(websites)),
            "weights": keywords_svc.OPPORTUNITY_WEIGHTS}


@router.get("/insights")
def insights_list(website: Optional[int] = None, page: int = 1, pageSize: int = 50,
                  db: Session = Depends(get_db)):
    page, page_size = _parse_page(page, pageSize)
    return insights_svc.list_insights(db, website, page_size, (page - 1) * page_size)


@router.post("/insights/generate")
def insights_generate(preset: Optional[str] = None, ai: Optional[str] = None,
                      from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
                      db: Session = Depends(get_db)):
    rng = _parse_range(preset, from_, to)
    ai_on = ai_settings.enabled
    stored = insights_svc.generate_insights(db, rng, ai_on and ai != "0")
    ideas = ideas_svc.generate_content_ideas(db, rng, ai_on)
    return {"ok": True, "generated": stored, "ideas": ideas, "ai": ai_on}


@router.get("/insights/content-ideas")
def content_ideas_list(website: Optional[int] = None, page: int = 1, pageSize: int = 50,
                       db: Session = Depends(get_db)):
    page, page_size = _parse_page(page, pageSize)
    return ideas_svc.list_content_ideas(db, website, page_size, (page - 1) * page_size)


# ---------- Alerts ----------

@router.get("/alerts/rules")
def alert_rules_list(db: Session = Depends(get_db)):
    return {"rows": alerts_svc.list_rules(db)}


@router.post("/alerts/rules")
def alert_rules_create(body: dict, db: Session = Depends(get_db)):
    return {"ok": True, "id": alerts_svc.create_rule(db, body)}


@router.patch("/alerts/rules/{rule_id}")
def alert_rules_update(rule_id: int, body: dict, db: Session = Depends(get_db)):
    if not alerts_svc.update_rule(db, rule_id, body):
        raise HTTPException(404, "rule not found")
    return {"ok": True}


@router.delete("/alerts/rules/{rule_id}")
def alert_rules_delete(rule_id: int, db: Session = Depends(get_db)):
    if not alerts_svc.delete_rule(db, rule_id):
        raise HTTPException(404, "rule not found")
    return {"ok": True}


@router.get("/alerts")
def alerts_list(status: Optional[str] = None, page: int = 1, pageSize: int = 50,
                db: Session = Depends(get_db)):
    page, page_size = _parse_page(page, pageSize)
    return alerts_svc.list_alerts(db, status, page_size, (page - 1) * page_size)


@router.post("/alerts/{alert_id}/status")
def alerts_set_status(alert_id: int, body: dict, db: Session = Depends(get_db)):
    status = str(body.get("status"))
    if status not in ("acknowledged", "resolved"):
        raise HTTPException(400, "status must be acknowledged|resolved")
    if not alerts_svc.set_alert_status(db, alert_id, status):
        raise HTTPException(404, "alert not found")
    return {"ok": True}


@router.post("/alerts/evaluate")
def alerts_evaluate(db: Session = Depends(get_db)):
    raised = alerts_svc.evaluate_rules(db)
    notified = alerts_svc.notify_pending(db)
    return {"ok": True, "raised": raised, "notified": notified}


# ---------- IndexNow ----------

def _indexnow_guard(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except indexnow_svc.IndexNowError as e:
        raise HTTPException(e.status, str(e))


@router.get("/indexnow/sites")
def indexnow_sites(db: Session = Depends(get_db)):
    return {"sites": indexnow_svc.list_sites(db), "endpoints": indexnow_svc.INDEXNOW_ENDPOINTS}


@router.get("/indexnow/submissions")
def indexnow_submissions(website: Optional[int] = None, db: Session = Depends(get_db)):
    return {"rows": indexnow_svc.list_submissions(db, 100, website)}


@router.post("/indexnow/{website_id}/key")
def indexnow_key(website_id: int, body: Optional[dict] = None, db: Session = Depends(get_db)):
    body = body or {}
    if body.get("rotate"):
        k = _indexnow_guard(indexnow_svc.rotate_key, db, website_id,
                            body.get("key") if isinstance(body.get("key"), str) and body.get("key") else None)
    else:
        k = _indexnow_guard(indexnow_svc.get_or_create_key, db, website_id)
    return {"key": k["key"], "verifiedAt": k["verified_at"]}


@router.get("/indexnow/{website_id}/key-file")
def indexnow_key_file(website_id: int, db: Session = Depends(get_db)):
    k = _indexnow_guard(indexnow_svc.get_or_create_key, db, website_id)
    return PlainTextResponse(k["key"], headers={
        "content-disposition": f'attachment; filename="{indexnow_svc.key_file_name(k["key"])}"',
        "cache-control": "no-store"})


@router.post("/indexnow/{website_id}/verify")
def indexnow_verify(website_id: int, db: Session = Depends(get_db)):
    return _indexnow_guard(indexnow_svc.verify_key_file, db, website_id)


@router.post("/indexnow/{website_id}/submit")
def indexnow_submit(website_id: int, body: dict, db: Session = Depends(get_db)):
    endpoint = body.get("endpoint") if isinstance(body.get("endpoint"), str) else None
    force = body.get("force") is True
    if body.get("sitemap") is True:
        w = _get_website(db, website_id)
        urls = _indexnow_guard(indexnow_svc.sitemap_urls, w.domain)
        return _indexnow_guard(indexnow_svc.submit_urls, db, website_id, urls,
                               endpoint=endpoint, trigger="sitemap", force=force)
    urls = body.get("urls")
    lst = urls if isinstance(urls, (list, str)) else []
    count = len(lst) if isinstance(lst, list) else len([l for l in str(lst).splitlines() if l.strip()])
    return _indexnow_guard(indexnow_svc.submit_urls, db, website_id, lst,
                           endpoint=endpoint, trigger="bulk" if count > 1 else "manual", force=force)


# ---------- Search + exports ----------

@router.get("/search")
def search(q: str = "", db: Session = Depends(get_db)):
    q = q.strip()
    if len(q) < 2:
        return {"websites": [], "keywords": [], "pages": []}
    return global_search(db, q)


@router.get("/export/csv")
def export_csv(section: str = "websites", preset: Optional[str] = None, websites: Optional[str] = None,
               from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
               db: Session = Depends(get_db)):
    try:
        csv = exports_svc.export_csv(db, section, _parse_website_ids(websites), _parse_range(preset, from_, to))
    except ValueError as e:
        raise HTTPException(400, str(e))
    return Response(csv, media_type="text/csv; charset=utf-8", headers={
        "content-disposition": f'attachment; filename="trafic-{section}-{_date.today().isoformat()}.csv"'})


@router.get("/export/pdf")
def export_pdf(preset: Optional[str] = None, websites: Optional[str] = None,
               compare: Optional[str] = None, compare_from: Optional[str] = None,
               compare_to: Optional[str] = None,
               from_: Optional[str] = Query(None, alias="from"), to: Optional[str] = None,
               db: Session = Depends(get_db)):
    rng = _parse_range(preset, from_, to)
    cmp_ = _parse_compare(compare, compare_from, compare_to, rng)
    pdf = exports_svc.export_pdf(db, _parse_website_ids(websites), rng, cmp_["range"], demo=False)
    return Response(pdf, media_type="application/pdf", headers={
        "content-disposition": f'attachment; filename="trafic-report-{rng[0]}_{rng[1]}.pdf"'})


# ---------- Integrations + sync control (step 4 route surface) ----------

from sqlalchemy import text as _text

from app.traffic import sync as sync_engine
from app.traffic.providers.registry import get_providers


@router.get("/integrations/status")
def integrations_status(db: Session = Depends(get_db)):
    connections = [dict(r) for r in db.execute(_text("SELECT * FROM tr_provider_connections ORDER BY provider")).mappings().all()]
    properties = [dict(r) for r in db.execute(_text("SELECT * FROM tr_provider_properties ORDER BY provider, external_id")).mappings().all()]
    jobs = [dict(r) for r in db.execute(_text("SELECT provider, status, COUNT(*) n FROM tr_sync_jobs GROUP BY provider, status")).mappings().all()]
    mapped_counts = {r["provider"]: r["c"] for r in db.execute(_text(
        "SELECT provider, COUNT(*) c FROM tr_website_provider_mappings GROUP BY provider")).mappings().all()}
    yandex_rows = db.execute(_text("SELECT COUNT(*) c FROM tr_daily_yandex_metrics")).scalar() or 0
    recent = [dict(r) for r in db.execute(_text("""SELECT j.*, w.domain website_domain FROM tr_sync_jobs j
        LEFT JOIN tr_websites w ON w.id = j.website_id ORDER BY j.queued_at DESC LIMIT 15""")).mappings().all()]
    providers = get_providers()

    def _cfg(name: str) -> str:
        try:
            h = providers[name].health()
            return "unconfigured" if h.status == "unconfigured" else "configured"
        except Exception:
            return "unconfigured"

    gsc_cfg, ga4_cfg = _cfg("gsc"), _cfg("ga4")
    return {
        "connections": connections, "properties": properties, "jobs": jobs, "recentJobs": recent,
        "mappedCounts": mapped_counts, "yandexRows": yandex_rows,
        "config": {
            "google": "configured" if "configured" in (gsc_cfg, ga4_cfg) else "unconfigured",
            "bing": _cfg("bing"),
            "yandex": _cfg("yandex"),
            "cloudflare": _cfg("cloudflare"),
            "ai": "configured" if ai_settings.enabled else "disabled",
        },
        "demoMode": False,
    }


@router.post("/integrations/{provider}/check")
def integrations_check(provider: str):
    if provider not in ("gsc", "ga4", "bing", "yandex", "cloudflare"):
        raise HTTPException(400, "provider must be gsc|ga4|bing|yandex|cloudflare")
    h = get_providers()[provider].health()
    return {"ok": h.ok, "status": h.status, "detail": getattr(h, "detail", None)}


@router.post("/sync/run")
def sync_run(body: Optional[dict] = None, db: Session = Depends(get_db)):
    body = body or {}
    website_id = int(body["websiteId"]) if body.get("websiteId") else None
    frm = str(body.get("from") or d.add_days(d.today(), -3))
    to = str(body.get("to") or d.add_days(d.today(), -1))
    provider = str(body["provider"]) if body.get("provider") else None
    if website_id:
        sites = [{"id": website_id}]
    else:
        sites = [dict(r) for r in db.execute(_text("SELECT id FROM tr_websites WHERE active = 1 AND sync_enabled = 1")).mappings().all()]
    providers = get_providers()
    configured = [n for n in ("gsc", "ga4", "bing", "yandex", "cloudflare")
                  if n in ("gsc", "ga4", "bing") or getattr(providers[n].health(), "status", "") != "unconfigured"]
    ids = []
    for s in sites:
        for p in ([provider] if provider else configured):
            ids.append(sync_engine.enqueue_sync(db, p, s["id"], frm, to))
    return {"ok": True, "jobs": ids}


@router.post("/discover")
def discover(db: Session = Depends(get_db)):
    n = sync_engine.discover_websites(db, get_providers())
    return {"ok": True, "websites": n}

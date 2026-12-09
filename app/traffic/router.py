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
    return db.query(m.TrWebsite).order_by(m.TrWebsite.domain).all()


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

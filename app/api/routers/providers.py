"""Provider status + freshness. Read-only except the admin-gated manual run."""
import os
import re
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import ProviderRun
from app.db.session import get_db
from app.providers.proxy import PROXIED
from app.providers.registry import all_providers, get_provider, provider_status

_RUNTIME_BLOCK_RE = re.compile(r"blocked|403|429", re.I)

router = APIRouter(prefix="/api/v1", tags=["providers"])


def _freshness(last_ok: Optional[datetime], interval_min: int, now: datetime) -> str:
    if last_ok is None:
        return "never"
    age_min = (now - last_ok).total_seconds() / 60
    if age_min <= interval_min * 1.5:
        return "fresh"
    return "stale" if age_min <= interval_min * 6 else "very_stale"


@router.get("/providers")
def list_providers(db: Session = Depends(get_db)):
    now = datetime.utcnow()
    out = []
    for p in all_providers():
        runs = db.query(ProviderRun).filter(ProviderRun.provider == p.name).order_by(ProviderRun.started_at.desc()).limit(20).all()
        last_ok = next((r for r in runs if r.status == "ok"), None)
        failures = 0
        for r in runs:
            if r.status == "failed":
                failures += 1
            elif r.status == "ok":
                break
        last = runs[0] if runs else None
        runtime_blocked = bool(p.blocker is None and failures >= 3 and last is not None
                               and last.error and _RUNTIME_BLOCK_RE.search(last.error))
        blocker = p.blocker
        if runtime_blocked:
            if "429" in (last.error or "") and "403" not in (last.error or ""):
                blocker = (f"Rate limited upstream: the last {failures} runs failed ({(last.error or '')[:160]}). "
                           "The provider runs on a longer interval with backoff and keeps earlier data.")
            else:
                blocker = (f"Runtime blocked: the last {failures} runs failed ({(last.error or '')[:160]})."
                           + (f" Set {PROXIED[p.name]} (or TRENDING_SCRAPE_PROXY) to route this provider through an egress proxy."
                              if p.name in PROXIED else ""))
        out.append({
            "name": p.name,
            "display_name": p.display_name,
            "status": provider_status(p).value,
            "blocker": blocker,
            "runtime_blocked": runtime_blocked,
            "capabilities": {k: v for k, v in vars(p.capabilities).items() if v} if hasattr(p.capabilities, "__dict__") else {},
            "terms_note": p.terms_note,
            "interval_minutes": p.default_interval_minutes,
            "required_env": list(p.required_env),
            "last_run_at": last.started_at.isoformat() + "Z" if last else None,
            "last_ok_at": last_ok.finished_at.isoformat() + "Z" if last_ok and last_ok.finished_at else None,
            "last_error": last.error if last and last.status == "failed" else None,
            "consecutive_failures": failures,
            "freshness": _freshness(last_ok.finished_at if last_ok else None, p.default_interval_minutes, now),
        })
    return {"providers": out}


@router.post("/providers/{name}/run")
async def run_provider_now(name: str, request: Request, x_api_key: Optional[str] = Header(None)):
    key = os.getenv("ADMIN_API_KEY")
    if not key or x_api_key != key:
        raise HTTPException(status_code=403, detail="Admin API key required")
    if get_provider(name) is None:
        raise HTTPException(status_code=404, detail="Unknown provider")
    scheduler = getattr(request.app.state, "scheduler", None)
    if scheduler is None:
        raise HTTPException(status_code=503, detail="Scheduler not running")
    run = await scheduler.run_provider(name)
    if run is None:
        raise HTTPException(status_code=409, detail="Provider unavailable or already running")
    return {"provider": name, "status": run.status, "items": run.items, "error": run.error}

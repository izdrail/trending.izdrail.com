"""Shorts Studio API (/api/v2/shorts): create shorts from trending news or manual scripts,
edit with natural language, track progress, preview and export. Generation happens in the
Shorts app; everything here is an orchestration proxy plus the local linkage table.
Session auth applies (outer gate), so generated videos stay private."""
from __future__ import annotations

import re
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from sqlalchemy.orm import Session

from app.core import auth
from app.db.session import get_db
from app.shorts import service as svc
from app.shorts.client import MAX_MEDIA_BYTES, ShortsChatHistoryMissing, ShortsClient, ShortsError, enabled, get_client
from app.shorts.news_source import SUMMARY_LIMIT, URL_LIMIT

PRIVATE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


def _gate(request: Request) -> None:
    """Fail closed on every Shorts route, independent of the outer middleware:
    the feature must be explicitly enabled AND the caller must hold a valid session."""
    if not enabled():
        from fastapi import HTTPException
        raise HTTPException(503, "Shorts Studio is disabled or its credential is unavailable")
    if not auth.valid_token(request.cookies.get(auth.COOKIE)):
        from fastapi import HTTPException
        raise HTTPException(401, "login required")


router = APIRouter(prefix="/api/v2/shorts", tags=["shorts"], dependencies=[Depends(_gate)])


def shorts_client() -> ShortsClient:
    return get_client()


class NewsSourceReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str = Field(min_length=1, max_length=SUMMARY_LIMIT)
    publisher_url: str = Field(min_length=1, max_length=URL_LIMIT)
    publisher_confirmed: StrictBool


class FromNews(BaseModel):
    article_id: int
    source_review: NewsSourceReview | None = None
    source_revision: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    auto_render: bool = False
    voice: str = Field("", max_length=120)
    captions: bool = True
    duration_s: float = Field(30.0, ge=10, le=90)
    force: bool = False
    visual_source: str = Field("auto", pattern="^(auto|ai)$")


class BatchFromNews(BaseModel):
    article_ids: List[int] = Field(min_length=1, max_length=20)
    auto_render: bool = False
    voice: str = Field("", max_length=120)
    captions: bool = True
    duration_s: float = Field(30.0, ge=10, le=90)
    visual_source: str = Field("auto", pattern="^(auto|ai)$")


class ManualShort(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    mode: str = Field("", pattern="^(|script|instruction)$")


class Message(BaseModel):
    text: str = Field(min_length=1, max_length=20000)
    mode: str = Field("", pattern="^(|script|instruction|command)$")


class DraftEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    draft_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    kind: str = Field(pattern="^(script|scene|visual|audio|style)$")
    narration: str | None = Field(None, max_length=20000)
    title: str | None = Field(None, min_length=1, max_length=140)
    video_style: str | None = Field(None, min_length=1, max_length=64)
    image_style: str | None = Field(None, min_length=1, max_length=64)
    visual_prompt: str | None = Field(None, max_length=500)
    scene_id: str | None = Field(None, pattern=r"^[a-zA-Z0-9_-]{1,32}$")
    headline: str | None = Field(None, max_length=140)
    transition: str | None = Field(None, max_length=40)
    voice_key: str | None = Field(None, max_length=130)
    voice_speed: float | None = Field(None, ge=0.5, le=2.0)
    music: bool | None = None
    music_volume: float | None = Field(None, ge=0, le=1)
    captions: bool | None = None
    revoice: bool | None = None


class VisualReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    draft_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision: str = Field(pattern="^(approved|subject_mismatch|suspect_lettering)$")


class DraftApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    draft_revision: str = Field(pattern=r"^[0-9a-f]{64}$")


class RenderRequest(BaseModel):
    draft_revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    quality: str = Field("standard", pattern="^(draft|standard|high)$")


def _err(exc: svc.ShortsServiceError):
    from fastapi import HTTPException
    return HTTPException(exc.status_code, str(exc))


@router.get("")
def list_projects(db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    rows = svc.list_rows(db, client if client.configured() else None)
    return {"projects": [svc.to_dict(r) for r in rows], "configured": client.configured()}


@router.get("/capabilities")
def capabilities(response: Response, client: ShortsClient = Depends(shorts_client)):
    response.headers.update(PRIVATE)
    return {"configured": client.configured()}


@router.get("/from-news/{article_id}/existing")
def existing_news_short(article_id: int, response: Response, db: Session = Depends(get_db)):
    response.headers.update(PRIVATE)
    row = svc.recoverable_article_project(db, article_id)
    return {"project": {"id": row.id, "status": row.status} if row else None}


@router.post("/from-news", status_code=201)
def create_from_news(body: FromNews, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    review = ((body.source_review.summary, body.source_review.publisher_url, body.source_review.publisher_confirmed)
              if body.source_review else None)
    try:
        row = svc.create_from_article(db, body.article_id, client, force=body.force,
                                      auto_render=body.auto_render, voice=body.voice,
                                      captions=body.captions, duration_s=body.duration_s,
                                      visual_source=body.visual_source, source_review=review,
                                      source_revision=body.source_revision)
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    return {"project": svc.to_dict(row)}


@router.post("/from-news/batch", status_code=201)
def create_batch(body: BatchFromNews, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    created, skipped = [], []
    for aid in body.article_ids:
        try:
            row = svc.create_from_article(db, aid, client, auto_render=body.auto_render,
                                          voice=body.voice, captions=body.captions,
                                          duration_s=body.duration_s, visual_source=body.visual_source)
            created.append(svc.to_dict(row))
        except svc.ShortsServiceError as exc:
            skipped.append({"article_id": aid, "reason": str(exc),
                            "needs_source_review": isinstance(exc, svc.SourceReviewRequired)})
    return {"created": created, "skipped": skipped}


@router.post("", status_code=201)
def create_manual(body: ManualShort, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.create_manual(db, body.text, client, body.mode)
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    return {"project": svc.to_dict(row)}


@router.get("/{project_id}")
def project_detail(project_id: int, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    remote = {}
    try:
        if row.remote_project_id and row.status != "removed":
            remote = client.state(row.remote_project_id)
            svc.sync_row(db, row, client, remote=remote)
    except ShortsError as exc:
        if exc.status_code == 410:
            svc.mark_removed(db, row)
        # A nonterminal remote error still returns the local mirror.
    if row.status == "removed":
        remote = {}  # a late remote success cannot revive old links or draft content
    reviews = remote.get("illustration_reviews", {})
    if isinstance(reviews, dict):
        for sid, item in reviews.items():
            if isinstance(item, dict):
                item.pop("image_url", None)
            asset = item.get("asset_sha256") if isinstance(item, dict) else None
            if isinstance(asset, str) and re.fullmatch(r"[0-9a-f]{64}", asset) and re.fullmatch(r"[A-Za-z0-9_-]{1,32}", sid):
                item["image_url"] = f"/api/v2/shorts/{row.id}/scenes/{sid}/illustration?asset={asset}"
    scenes = remote.get("scenes")
    if isinstance(scenes, list):
        for item in scenes:
            if isinstance(item, dict):
                item.pop("image_url", None)
            sid = item.get("id") if isinstance(item, dict) else None
            digest = item.get("image_sha256") if isinstance(item, dict) else None
            if isinstance(sid, str) and isinstance(digest, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,32}", sid) and re.fullmatch(r"[0-9a-f]{64}", digest):
                item["image_url"] = f"/api/v2/shorts/{row.id}/scenes/{sid}/illustration?asset={digest}"
    version = remote.get("output_version")
    links = {}
    if isinstance(version, str) and re.fullmatch(r"[0-9a-f]{12}", version):
        links = {name: f"/api/v2/shorts/{row.id}/{name}?version={version}"
                 for name in ("video", "thumbnail", "export")}
        outputs = remote.get("outputs")
        if isinstance(outputs, dict):
            links.update({kind: f"/api/v2/shorts/{row.id}/render-files/{kind}?version={version}"
                          for kind, name in {"captions": "captions.srt", "metadata": "metadata.json", "report": "report.md"}.items()
                          if outputs.get(name) is True})
    return {"project": svc.to_dict(row), "remote": remote, "links": links}


@router.get("/{project_id}/chat")
def managed_chat(project_id: int, response: Response, db: Session = Depends(get_db),
                 client: ShortsClient = Depends(shorts_client)):
    response.headers.update(PRIVATE)
    row = None
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        if not row.remote_project_id:
            raise svc.ShortsServiceError("This project's chat is not ready yet", 409)
        try:
            data = client.managed_chat(row.remote_project_id)
        except ShortsChatHistoryMissing:
            # A verified old v3 peer can still accept the original draft-only messages route.
            # Never use the send-only mode for a missing project, auth error, outage or new peer.
            if not client.legacy_chat_available(row.remote_project_id):
                raise HTTPException(503, "Project chat history is unavailable on the paired Shorts service") from None
            data = {"legacy": True, "messages": [], "queued": 0, "running": 0, "older_messages": False}
    except ShortsError as exc:
        if row and exc.status_code == 410:
            svc.mark_removed(db, row)
        if exc.status_code == 404:
            raise HTTPException(503, "Project chat is unavailable on the paired Shorts service") from None
        raise _err(svc.ShortsServiceError(str(exc), exc.status_code or 502))
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    svc.require_not_removed(row)
    return data


@router.post("/{project_id}/messages")
def send_message(project_id: int, body: Message, db: Session = Depends(get_db),
                 client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        state = svc.post_message(db, row, body.text, client, body.mode)
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    return {"project": svc.to_dict(row), "remote": state}


@router.get("/{project_id}/scenes/{sid}/illustration")
def illustration(project_id: int, sid: str, asset: str = Query(..., pattern=r"^[0-9a-f]{64}$"),
                 db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        return _proxy(client.illustration(row.remote_project_id, sid, asset), "image/jpeg")
    except (ShortsError, svc.ShortsServiceError) as exc:
        raise _err(exc if isinstance(exc, svc.ShortsServiceError) else svc.ShortsServiceError(str(exc), exc.status_code or 502))


@router.post("/{project_id}/scenes/{sid}/review")
def review_illustration(project_id: int, sid: str, body: VisualReview, db: Session = Depends(get_db),
                        client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        client.review_illustration(row.remote_project_id, sid, body.model_dump())
    except (ShortsError, svc.ShortsServiceError) as exc:
        raise _err(exc if isinstance(exc, svc.ShortsServiceError) else svc.ShortsServiceError(str(exc), exc.status_code or 502))
    return {"ok": True}


@router.get("/{project_id}/history")
def history(project_id: int, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        if not row.remote_project_id:
            raise svc.ShortsServiceError("Wait for the original project to be linked", 409)
        items = client.generation_history(row.remote_project_id).get("history", [])
        db.refresh(row)
        svc.require_not_removed(row)
        safe_history = []
        for entry in items[:25]:
            version = entry.get("output_version")
            links = {}
            if isinstance(version, str) and re.fullmatch(r"[0-9a-f]{12}", version):
                links = {name: f"/api/v2/shorts/{row.id}/{name}?version={version}" for name in ("video", "export")}
            safe_history.append({**{key: entry.get(key) for key in ("id", "kind", "status", "stage", "attempts", "created_at")},
                                 "links": links})
        return {"history": safe_history}
    except ShortsError as exc:
        if exc.status_code == 410:
            svc.mark_removed(db, row)
        raise _err(svc.ShortsServiceError(str(exc), exc.status_code or 502))
    except svc.ShortsServiceError as exc:
        raise _err(exc)


@router.get("/{project_id}/voices")
def project_voices(project_id: int, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        if not row.remote_project_id:
            raise svc.ShortsServiceError("Wait for the original project to be linked", 409)
        return client.public_voices(row.remote_project_id)
    except ShortsError as exc:
        if exc.status_code == 410:
            svc.mark_removed(db, row)
        raise _err(svc.ShortsServiceError(str(exc), exc.status_code or 502))
    except svc.ShortsServiceError as exc:
        raise _err(exc)


@router.post("/{project_id}/draft", status_code=202)
def edit_draft(project_id: int, body: DraftEdit, db: Session = Depends(get_db),
               client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        if not row.remote_project_id:
            raise svc.ShortsServiceError("Wait for the original project to be linked", 409)
        client.draft_controls(row.remote_project_id, body.model_dump(exclude_none=True))
        svc.require_not_removed(svc.sync_row(db, row, client))
    except ShortsError as exc:
        if exc.status_code == 410:
            svc.mark_removed(db, row)
        raise _err(svc.ShortsServiceError(str(exc), exc.status_code or 502))
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    return {"project": svc.to_dict(row)}


@router.post("/{project_id}/approval")
def approve_draft(project_id: int, body: DraftApproval, response: Response, db: Session = Depends(get_db),
                  client: ShortsClient = Depends(shorts_client)):
    response.headers.update(PRIVATE)
    try:
        row = svc.get_row(db, project_id)
        return svc.approve_draft(db, row, client, body.draft_revision)
    except svc.ShortsServiceError as exc:
        raise _err(exc)


@router.post("/{project_id}/render")
def render_project(project_id: int, body: RenderRequest, db: Session = Depends(get_db),
                   client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.render(db, row, client, body.quality, draft_revision=body.draft_revision)
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    return {"project": svc.to_dict(row)}


@router.post("/{project_id}/retry")
def retry_project(project_id: int, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.retry(db, row, client)
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    return {"project": svc.to_dict(row)}


@router.post("/{project_id}/cancel")
def cancel_project(project_id: int, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.cancel(db, row, client)
    except svc.ShortsServiceError as exc:
        raise _err(exc)
    return {"project": svc.to_dict(row)}


def _proxy(resp, media_type: str, filename: Optional[str] = None):
    """Send a bounded upstream stream to the authenticated browser, without buffering the video."""
    headers = dict(PRIVATE)
    if filename:
        headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    if media_type == "video/mp4":
        headers["Accept-Ranges"] = "bytes"
    if resp.headers.get("content-range"):
        headers["Content-Range"] = resp.headers["content-range"]
    if resp.status_code == 416:
        resp.close()
        return Response(status_code=416, headers=headers)  # never forward an upstream error body
    count = int(resp.headers["content-length"])
    headers["Content-Length"] = str(count)

    def blocks():
        remaining = min(count, MAX_MEDIA_BYTES)
        try:
            for data in resp.iter_bytes(chunk_size=65536):
                if len(data) > remaining:
                    raise IOError("Media body exceeds declared length")
                remaining -= len(data)
                yield data
            if remaining:
                raise IOError("Media body ended early")
        finally:
            resp.close()

    return StreamingResponse(blocks(), status_code=resp.status_code, media_type=media_type, headers=headers,
                             background=BackgroundTask(resp.close))


OutputVersion = Query(..., pattern=r"^[0-9a-f]{12}$")


@router.get("/{project_id}/video")
def video(project_id: int, request: Request, version: str = OutputVersion, db: Session = Depends(get_db),
          client: ShortsClient = Depends(shorts_client)):
    """Stream the rendered short; Range requests are forwarded so seeking works."""
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        resp = client.video(row.remote_project_id, request.headers.get("range", ""), version=version)
    except (ShortsError, svc.ShortsServiceError) as exc:
        raise _err(exc if isinstance(exc, svc.ShortsServiceError) else svc.ShortsServiceError(str(exc), exc.status_code or 502))
    return _proxy(resp, "video/mp4")

@router.get("/{project_id}/thumbnail")
def thumbnail(project_id: int, version: str = OutputVersion, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        return _proxy(client.thumbnail(row.remote_project_id, version=version), "image/jpeg")
    except (ShortsError, svc.ShortsServiceError) as exc:
        raise _err(exc if isinstance(exc, svc.ShortsServiceError) else svc.ShortsServiceError(str(exc), exc.status_code or 502))


@router.get("/{project_id}/render-files/{kind}")
def render_file(project_id: int, kind: str, version: str = OutputVersion, db: Session = Depends(get_db),
                client: ShortsClient = Depends(shorts_client)):
    file = {"captions": ("captions.srt", "text/plain"), "metadata": ("metadata.json", "application/json"),
            "report": ("report.md", "text/markdown")}.get(kind)
    if not file:
        raise HTTPException(404, "Unknown render file")
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        return _proxy(client.render_file(row.remote_project_id, kind, version), file[1], filename=file[0])
    except (ShortsError, svc.ShortsServiceError) as exc:
        raise _err(exc if isinstance(exc, svc.ShortsServiceError) else svc.ShortsServiceError(str(exc), exc.status_code or 502))


@router.get("/{project_id}/export")
def export(project_id: int, version: str = OutputVersion, db: Session = Depends(get_db), client: ShortsClient = Depends(shorts_client)):
    try:
        row = svc.get_row(db, project_id)
        svc.require_not_removed(row)
        return _proxy(client.export_zip(row.remote_project_id, version=version), "application/zip", filename=f"{row.remote_project_id}.zip")
    except (ShortsError, svc.ShortsServiceError) as exc:
        raise _err(exc if isinstance(exc, svc.ShortsServiceError) else svc.ShortsServiceError(str(exc), exc.status_code or 502))

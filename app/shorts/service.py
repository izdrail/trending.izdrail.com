"""Shorts Studio service: links Trending news articles to projects in the Shorts app.

The Shorts app owns generation; this module owns the local linkage table (which news story a
short was made from, with its headline/description/attribution preserved) and mirrors remote
status so progress survives page leaves and reloads. All remote calls go through ShortsClient.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import List, Optional
from uuid import uuid4

from sqlalchemy import case
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import ArticleRow, ShortsProjectRow
from app.shorts.client import ShortsClient, ShortsError, ShortsProtocolError
from app.shorts.news_source import REVIEW_REQUIRED, publisher_host, publisher_url, story_revision, summary_text

ACTIVE = ("creating", "queued", "preparing", "ready", "rendering")  # states where a duplicate create makes no sense
RENDER_STAGES = {"compose", "check", "qa", "render", "finalize"}
CREATION_GRACE = timedelta(seconds=45)  # longer than the normal upstream connection/read timeout
PENDING_RECEIPT = "Waiting for the Shorts creation receipt. Retry resumes this request without starting another project."
IMAGE_RETRY_HELD = "The image worker could not take this request. Your saved draft is unchanged. Retry this illustration when capacity is available."


class ShortsServiceError(Exception):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


class SourceReviewRequired(ShortsServiceError):
    def __init__(self):
        super().__init__(REVIEW_REQUIRED, 422)


def map_remote(remote: dict) -> dict:
    """Remote state payload -> local mirror fields. A running or failed job always wins over a
    stale final.mp4 from an earlier render (honest status; the file alone is not 'done')."""
    job = remote.get("job") or {}
    outputs = remote.get("outputs") or {}
    js = job.get("status") or ""
    stage = job.get("stage") or ""
    progress = float(job.get("progress") or 0)
    if js == "queued" and stage == "waiting_dispatch":
        return {"status": "queued", "stage": stage, "progress": 0.0, "has_video": 0,
                "error": "The worker could not start this job. Retry resumes the same job."}
    if js == "running":
        return {"status": "rendering" if stage in RENDER_STAGES else "preparing",
                "stage": stage, "progress": progress, "has_video": 0, "error": ""}
    if outputs.get("final.mp4") and js == "done" and job.get("kind") in ("full", "render"):
        return {"status": "done", "stage": stage or "done", "progress": 1.0, "has_video": 1, "error": ""}
    hold = job.get("hold")
    if (js == "failed" and stage == "media" and job.get("kind") == "chat_action"
            and remote.get("status") in ("ready", "done") and remote.get("draft_revision")
            and isinstance(hold, dict) and hold.get("code") == "image_capacity_visual"
            and any(isinstance(scene, dict) and scene.get("id") == hold.get("scene_id")
                    and scene.get("can_regenerate") is True for scene in remote.get("scenes") or [])):
        return {"status": "ready", "stage": stage, "progress": 0.0, "has_video": 0,
                "error": IMAGE_RETRY_HELD}
    if js == "failed" and stage == "needs_review":
        review_hints = ("Edit the narration to use the source date or neutral wording before rendering.",
                        "Review the current news illustrations before rendering.")
        return {"status": "ready", "stage": stage, "progress": 0.0, "has_video": 0,
                "error": job["error"] if job.get("error") in review_hints else
                         "The draft changed before rendering. Reload and review it before generating."}
    if js == "failed":
        return {"status": "failed", "stage": stage, "progress": progress, "has_video": 0,
                "error": (job.get("error") or "generation failed")[:500]}
    if js == "cancelled":
        return {"status": "cancelled", "stage": stage, "progress": progress, "has_video": 0, "error": ""}
    if js == "done":
        return {"status": "ready", "stage": stage, "progress": 1.0, "has_video": 0, "error": ""}
    return {"status": "queued", "stage": stage, "progress": progress, "has_video": 0, "error": ""}


def to_dict(row: ShortsProjectRow) -> dict:
    return {"id": row.id, "article_id": row.article_id, "remote_project_id": row.remote_project_id,
            "title": row.title, "headline": row.headline, "description": row.description,
            "source_url": row.source_url, "source_name": row.source_name, "published_at": row.published_at,
            "voice": row.voice, "status": row.status, "stage": row.stage, "progress": row.progress,
            "has_video": bool(row.has_video), "error": row.error,
            "created_at": row.created_at.isoformat() + "Z" if row.created_at else None,
            "updated_at": row.updated_at.isoformat() + "Z" if row.updated_at else None}


REMOVED_MESSAGE = "This Short was removed from Shorts Studio. No replacement was created."


def update_not_removed(db: Session, row: ShortsProjectRow, **fields) -> ShortsProjectRow:
    # This comparison must happen in the UPDATE, not against a pre-request ORM snapshot.
    (db.query(ShortsProjectRow).filter(ShortsProjectRow.id == row.id, ShortsProjectRow.status != "removed")
     .update({**fields, "updated_at": datetime.utcnow()}, synchronize_session=False))
    db.commit()
    db.refresh(row)
    return row


def mark_removed(db: Session, row: ShortsProjectRow) -> ShortsProjectRow:
    return update_not_removed(db, row, status="removed", error=REMOVED_MESSAGE,
                              stage="", progress=0.0, has_video=0, creation_request=None)


def require_not_removed(row: ShortsProjectRow) -> None:
    if row.status == "removed":
        raise ShortsServiceError(REMOVED_MESSAGE, 410)


def sync_row(db: Session, row: ShortsProjectRow, client: ShortsClient, remote: Optional[dict] = None) -> ShortsProjectRow:
    """Mirror live state; only an explicit tombstone clears a linked project."""
    if not row.remote_project_id or row.status == "removed":
        return row
    if remote is None:
        try:
            remote = client.state(row.remote_project_id)
        except ShortsError as exc:
            return mark_removed(db, row) if exc.status_code == 410 else row
    fields = map_remote(remote)
    if remote.get("title"):
        fields["title"] = remote["title"]
    return update_not_removed(db, row, **fields)


def _active_for_article(db: Session, article_id: int) -> Optional[ShortsProjectRow]:
    return (db.query(ShortsProjectRow)
            .filter(ShortsProjectRow.article_id == article_id, ShortsProjectRow.status.in_(ACTIVE))
            .order_by(ShortsProjectRow.id.desc()).first())


def recoverable_article_project(db: Session, article_id: int) -> Optional[ShortsProjectRow]:
    """Prefer the project blocking a duplicate, otherwise the newest non-removed project. Local read only."""
    active_first = case((ShortsProjectRow.status.in_(ACTIVE), 0), else_=1)
    return (db.query(ShortsProjectRow).filter(ShortsProjectRow.article_id == article_id,
                                             ShortsProjectRow.status != "removed")
            .order_by(active_first, ShortsProjectRow.id.desc()).first())


def require_creation_protocol(client: ShortsClient) -> None:
    try:
        client.require_creation_protocol()
    except ShortsError as exc:
        raise ShortsServiceError(str(exc), exc.status_code or 502) from exc


def create_from_article(db: Session, article_id: int, client: ShortsClient, *, force: bool = False,
                        auto_render: bool = False, voice: str = "", captions: bool = True,
                        duration_s: float = 30.0, visual_source: str = "auto",
                        source_review: Optional[tuple[str, str, bool]] = None,
                        source_revision: str | None = None) -> ShortsProjectRow:
    art = db.query(ArticleRow).filter(ArticleRow.id == article_id).first()
    if art is None:
        raise ShortsServiceError("Article not found", 404)
    existing = _active_for_article(db, article_id)
    if existing is not None:
        # Treat the earlier flag as advisory. A pending or active project cannot be abandoned as a side effect.
        raise ShortsServiceError(f"A short is already active for this story (project {existing.id})", 409)
    if source_review is not None and source_revision is None:
        raise ShortsServiceError("Reload the story before reviewing its source.", 422)
    if source_revision is not None and source_revision != story_revision(art):
        raise ShortsServiceError("This story changed since you opened it. Reload the story and review the source again.", 412)
    if auto_render:
        raise ShortsServiceError("Review the news draft and illustrations before rendering.", 422)
    supplied_summary, supplied_url, publisher_confirmed = source_review or (art.summary or "", art.url, False)
    try:
        description = summary_text(supplied_summary)
        source_url = publisher_url(supplied_url)
    except ValueError as exc:
        if source_review is None:
            raise SourceReviewRequired() from None
        raise ShortsServiceError(str(exc), 422) from None
    if source_review is not None:
        if publisher_confirmed is not True:
            raise ShortsServiceError("Confirm that this is the same story from the original publisher.", 422)
        try:
            stored_host = publisher_host(art.url)
        except ValueError:
            # Opaque news links do not identify a publisher domain. The signed-in editor attests the match.
            stored_host = None
        if stored_host and stored_host != publisher_host(source_url):
            raise ShortsServiceError("Use the same publisher as the stored story, or select another story.", 422)
    require_creation_protocol(client)
    payload = {"headline": art.title, "description": description,
               "source_url": source_url, "source_name": art.source or "",
               "published_at": art.published_at.date().isoformat() if art.published_at else "",
               "auto_render": False, "voice": voice, "captions": captions, "duration_s": duration_s,
               "visual_source": visual_source}
    # insert first (status 'creating'): the partial unique index blocks a concurrent duplicate
    # BEFORE any remote work starts. A timeout after remote acceptance still requires reconciliation.
    row = ShortsProjectRow(article_id=art.id, remote_project_id=None, title=art.title,
                           headline=art.title, description=description, source_url=source_url,
                           source_name=art.source or "",
                           published_at=payload["published_at"], voice=voice, status="creating",
                           creation_key=str(uuid4()), creation_request=payload)
    db.add(row)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise ShortsServiceError("A short is already active for this story", 409)
    return submit_reserved(db, row, client)


def _record_receipt(db: Session, row: ShortsProjectRow, remote_id: str) -> ShortsProjectRow:
    (db.query(ShortsProjectRow).filter(ShortsProjectRow.id == row.id,
                                      ShortsProjectRow.remote_project_id.is_(None),
                                      ShortsProjectRow.status == "creating")
     .update({"remote_project_id": remote_id, "status": "queued", "error": "",
              "creation_request": None, "updated_at": datetime.utcnow()}, synchronize_session=False))
    db.commit()
    db.refresh(row)
    return row


def submit_reserved(db: Session, row: ShortsProjectRow, client: ShortsClient) -> ShortsProjectRow:
    payload = row.creation_request
    if not payload or not row.creation_key:
        raise ShortsServiceError("No pending creation to retry", 409)
    try:
        if row.article_id is not None:
            receipt = client.create_news_short(payload, row.creation_key)
        else:
            receipt = client.create_manual(payload["text"], payload["mode"], row.creation_key)
    except ShortsError as exc:
        if exc.status_code == 410:
            return mark_removed(db, row)
        if exc.status_code == 422:
            update_not_removed(db, row, status="failed", error="The Shorts app rejected the creation details", creation_request=None)
            raise ShortsServiceError(row.error, 422) from exc
        # An uncertain response may have followed acceptance upstream. Retain the key and never create a replacement.
        (db.query(ShortsProjectRow).filter(ShortsProjectRow.id == row.id, ShortsProjectRow.status == "creating")
         .update({"error": PENDING_RECEIPT},
                 synchronize_session=False))
        db.commit()
        db.refresh(row)
        if isinstance(exc, ShortsProtocolError):
            raise ShortsServiceError(str(exc), exc.status_code or 502) from exc
        return row
    return _record_receipt(db, row, receipt["project_id"])


def reconcile_creation(db: Session, row: ShortsProjectRow, client: ShortsClient) -> ShortsProjectRow:
    """Recover a lost response/writeback without making a new generation request."""
    if row.status != "creating" or row.remote_project_id or not row.creation_key:
        return row
    try:
        receipt = client.creation_receipt(row.creation_key)
    except ShortsError as exc:
        if exc.status_code == 410:
            return mark_removed(db, row)
        if exc.status_code == 404 and not row.error and row.created_at <= datetime.utcnow() - CREATION_GRACE:
            # A process can stop before its first submission. Expose the original pending key for explicit retry.
            (db.query(ShortsProjectRow).filter(ShortsProjectRow.id == row.id, ShortsProjectRow.status == "creating",
                                              ShortsProjectRow.remote_project_id.is_(None))
             .update({"error": PENDING_RECEIPT}, synchronize_session=False))
            db.commit()
            db.refresh(row)
        return row
    return _record_receipt(db, row, receipt["project_id"])


def create_manual(db: Session, text: str, client: ShortsClient, mode: str = "") -> ShortsProjectRow:
    text = text.strip()
    if not text:
        raise ShortsServiceError("Paste a script or tell me what video to make", 422)
    require_creation_protocol(client)
    title = " ".join(text.split()[:7])[:80]
    row = ShortsProjectRow(article_id=None, title=title, status="creating", creation_key=str(uuid4()),
                           creation_request={"text": text, "mode": mode})
    db.add(row)
    db.commit()
    return submit_reserved(db, row, client)


def get_row(db: Session, project_id: int) -> ShortsProjectRow:
    row = db.query(ShortsProjectRow).filter(ShortsProjectRow.id == project_id).first()
    if row is None:
        raise ShortsServiceError("Project not found", 404)
    return row


def list_rows(db: Session, client: Optional[ShortsClient] = None, limit: int = 60) -> List[ShortsProjectRow]:
    rows = (db.query(ShortsProjectRow).order_by(ShortsProjectRow.id.desc()).limit(limit).all())
    if client is not None:
        for r in rows:
            if r.status in ACTIVE:
                sync_row(db, r, client)
    return rows


def post_message(db: Session, row: ShortsProjectRow, text: str, client: ShortsClient, mode: str = "") -> dict:
    require_not_removed(row)
    if not text.strip():
        raise ShortsServiceError("Message is empty", 422)
    try:
        state = client.message(row.remote_project_id, text.strip())
    except ShortsError as exc:
        if exc.status_code == 410:
            mark_removed(db, row)
        raise ShortsServiceError(str(exc), exc.status_code or 502)
    require_not_removed(sync_row(db, row, client))
    return state


def approve_draft(db: Session, row: ShortsProjectRow, client: ShortsClient, revision: str) -> dict:
    require_not_removed(row)
    if not row.remote_project_id:
        raise ShortsServiceError("Wait for the original project to be linked", 409)
    try:
        return client.approve_draft(row.remote_project_id, revision)
    except ShortsError as exc:
        if exc.status_code == 410:
            mark_removed(db, row)
        raise ShortsServiceError(str(exc), exc.status_code or 502) from exc


def render(db: Session, row: ShortsProjectRow, client: ShortsClient, quality: str = "standard", *, draft_revision: str) -> None:
    require_not_removed(row)
    try:
        client.render(row.remote_project_id, quality, draft_revision=draft_revision,
                      require_approval=row.article_id is not None or bool(row.source_url))
    except ShortsError as exc:
        if exc.status_code == 410:
            mark_removed(db, row)
        raise ShortsServiceError(str(exc), exc.status_code or 502)
    require_not_removed(update_not_removed(db, row, status="rendering"))


def retry(db: Session, row: ShortsProjectRow, client: ShortsClient) -> None:
    """Project-scoped retry: the Shorts side derives the latest job from the project."""
    require_not_removed(row)
    if row.status == "creating" and not row.remote_project_id:
        submit_reserved(db, row, client)
        return
    try:
        client.retry(row.remote_project_id, require_approval=row.article_id is not None or bool(row.source_url))
    except ShortsError as exc:
        if exc.status_code == 410:
            mark_removed(db, row)
        raise ShortsServiceError(str(exc), exc.status_code or 502)
    require_not_removed(update_not_removed(db, row, status="queued", error=""))


def cancel(db: Session, row: ShortsProjectRow, client: ShortsClient) -> None:
    require_not_removed(row)
    try:
        client.cancel(row.remote_project_id)
    except ShortsError as exc:
        if exc.status_code == 410:
            mark_removed(db, row)
        raise ShortsServiceError(str(exc), exc.status_code or 502)
    sync_row(db, row, client)

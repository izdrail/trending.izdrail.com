"""Shorts Studio: news-to-short linkage, duplicate guard, status mirroring, API surface."""
import pytest
from fastapi.testclient import TestClient

from app.db.models import ArticleRow, ShortsProjectRow
from app.shorts import service as svc
from app.shorts.client import ShortsError
from app.shorts.news_source import story_revision


class FakeShortsClient:
    """In-memory stand-in for the Shorts app: records calls, serves a controllable state."""

    def __init__(self):
        self.created = []
        self.chats = []
        self.messages = []
        self.rendered = []
        self.retried = []
        self.cancelled = []
        self.next_pid = 0
        self.remote = {"title": "T", "status": "ready", "stages": [],
                       "job": {"id": "job-1", "kind": "prepare", "status": "done", "stage": "media",
                               "progress": 1.0, "attempts": 1, "error": None},
                       "outputs": {"final.mp4": False}, "script": None, "scenes": []}

    def require_creation_protocol(self):
        pass

    def configured(self):
        return True

    def availability(self):
        from app.shorts.client import availability_payload
        return availability_payload("verified_legacy")

    def create_news_short(self, payload, operation_id):
        self.created.append(payload)
        self.next_pid += 1
        return {"project_id": f"remote-{self.next_pid}", "job": "prepare", "state_url": "x"}

    def create_manual(self, text, mode, operation_id):
        self.chats.append((text, mode))
        self.next_pid += 1
        return {"project_id": f"remote-{self.next_pid}"}

    def message(self, pid, text):
        self.messages.append((pid, text))
        return {"ok": True}

    def state(self, pid):
        return self.remote

    def render(self, pid, quality="standard", *, draft_revision, require_approval=False):
        self.rendered.append((pid, quality, draft_revision))

    def retry(self, pid, *, require_approval=False):
        self.retried.append(pid)

    def cancel(self, pid):
        self.cancelled.append(pid)


@pytest.fixture
def client_fake():
    return FakeShortsClient()


@pytest.fixture
def article(db):
    a = ArticleRow(url="https://news.example/story", provider="google_news", title="Big story",
                   source="Example News", summary="A summary of the story.", keyword="story")
    db.add(a)
    db.commit()
    db.refresh(a)
    return a


def test_create_from_news_preserves_the_article_linkage(db, article, client_fake):
    row = svc.create_from_article(db, article.id, client_fake, voice="en_GB-alba-medium")
    assert row.article_id == article.id
    assert row.remote_project_id == "remote-1"
    assert row.headline == "Big story" and row.source_name == "Example News"
    payload = client_fake.created[0]
    assert payload["headline"] == "Big story"
    assert payload["description"] == "A summary of the story."
    assert payload["source_url"] == "https://news.example/story"
    assert payload["source_name"] == "Example News"
    assert payload["voice"] == "en_GB-alba-medium"


def test_duplicate_active_short_is_blocked(db, article, client_fake):
    svc.create_from_article(db, article.id, client_fake)
    with pytest.raises(svc.ShortsServiceError) as e:
        svc.create_from_article(db, article.id, client_fake)
    assert e.value.status_code == 409
    with pytest.raises(svc.ShortsServiceError) as forced:
        svc.create_from_article(db, article.id, client_fake, force=True)
    assert forced.value.status_code == 409 and len(client_fake.created) == 1


def test_unknown_article_is_404(db, client_fake):
    with pytest.raises(svc.ShortsServiceError) as e:
        svc.create_from_article(db, 999, client_fake)
    assert e.value.status_code == 404


def test_status_mapping_covers_the_pipeline_states():
    with pytest.raises(ShortsError):
        svc.map_remote({"outputs": {"final.mp4": True}, "job": {}})
    assert svc.map_remote({"outputs": {}, "job": {"status": "failed", "error": "boom"}})["status"] == "failed"
    assert svc.map_remote({"outputs": {}, "job": {"status": "running", "stage": "script"}})["status"] == "preparing"
    assert svc.map_remote({"outputs": {}, "job": {"status": "running", "stage": "render"}})["status"] == "rendering"
    assert svc.map_remote({"outputs": {}, "job": {"status": "done", "stage": "media"}})["status"] == "ready"
    with pytest.raises(ShortsError):
        svc.map_remote({"outputs": {}, "job": {}})


def test_sync_mirrors_remote_status(db, article, client_fake):
    row = svc.create_from_article(db, article.id, client_fake)
    svc.sync_row(db, row, client_fake)
    assert row.status == "ready"
    client_fake.remote = {"title": "T", "job": {"status": "failed", "stage": "media", "progress": 0.4,
                                                "error": "no media"}, "outputs": {"final.mp4": False}}
    svc.sync_row(db, row, client_fake)
    assert row.status == "failed" and row.error == svc.FAILED_MESSAGE


def test_remote_outage_keeps_the_local_mirror(db, article, client_fake):
    row = svc.create_from_article(db, article.id, client_fake)

    def down(pid):
        raise ShortsError("connection refused")

    client_fake.state = down
    svc.sync_row(db, row, client_fake)
    assert row.status == "queued"  # unchanged, no exception


def test_manual_create_uses_the_chat_pipeline(db, client_fake):
    row = svc.create_manual(db, "A script about the weather today.", client_fake)
    assert row.article_id is None
    assert client_fake.chats[0][0].startswith("A script")


# ---- API surface ----

@pytest.fixture
def api_client(db, client_fake, monkeypatch):
    from app.factory import create_app
    from app.shorts import client as client_mod
    monkeypatch.setattr(client_mod, "_client", client_fake)
    monkeypatch.setenv("SHORTS_SYNC_ENABLED", "false")  # deterministic: no background ticks during API tests
    monkeypatch.setenv("SHORTS_STUDIO_ENABLED", "true")
    monkeypatch.setenv("SHORTS_API_TOKEN", "test-token")
    monkeypatch.setenv("AUTH_USERNAME", "admin")
    monkeypatch.setenv("AUTH_PASSWORD", "test-password")
    app = create_app(start_scheduler=False)
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"username": "admin", "password": "test-password"})
        assert r.status_code == 200, r.text
        yield c


ENGINE_HOLD = ("Illustrations are paused because the configured image worker could not take the request. "
               "Your script is saved. Retry this project when capacity is available.")


def _held_remote(**over):
    remote = {"title": "T", "status": "ready", "draft_revision": "d" * 64,
              "outputs": {"final.mp4": False},
              "job": {"id": "job-9", "kind": "chat_action", "status": "failed", "stage": "media",
                      "progress": 0.4, "attempts": 1, "error": ENGINE_HOLD,
                      "hold": {"code": "image_capacity_visual", "scene_id": "s01"}},
              "scenes": [{"id": "s01", "can_regenerate": True}]}
    remote.update(over)
    return remote


def test_held_illustration_retry_maps_to_ready_with_retry_retained(api_client, article, client_fake):
    """Real route + service mapping; only the upstream engine is faked. A scoped illustration
    retry held on image-worker capacity must not make the intact draft look failed: the project
    stays ready, the held reason is surfaced, and the scene still offers its Retry control."""
    r = api_client.post("/api/v2/shorts/from-news", json={"article_id": article.id})
    assert r.status_code == 201, r.text
    pid = r.json()["project"]["id"]
    client_fake.remote = _held_remote()
    d = api_client.get(f"/api/v2/shorts/{pid}")
    assert d.status_code == 200, d.text
    project = d.json()["project"]
    assert project["status"] == "ready"
    assert project["stage"] == "media"
    assert project["error"] == svc.IMAGE_RETRY_HELD
    assert d.json()["remote"]["scenes"][0]["can_regenerate"] is True
    # capacity clears, the explicit second retry succeeds, and the hold message clears
    client_fake.remote = {"title": "T", "status": "ready", "draft_revision": "e" * 64,
                          "outputs": {"final.mp4": False},
                          "job": {"id": "job-10", "kind": "structured_draft", "status": "done",
                                  "stage": "media", "progress": 1.0, "attempts": 1, "error": None}}
    project = api_client.get(f"/api/v2/shorts/{pid}").json()["project"]
    assert project["status"] == "ready" and project["error"] == ""


def test_capacity_hold_outside_a_scoped_retry_still_fails(api_client, article, client_fake):
    """The narrow mapping must not swallow real failures: initial prepare holds, non-draft jobs
    and other media errors keep the existing failed mapping."""
    r = api_client.post("/api/v2/shorts/from-news", json={"article_id": article.id})
    assert r.status_code == 201, r.text
    pid = r.json()["project"]["id"]
    # same marker on the initial prepare job (no draft yet): still failed
    client_fake.remote = _held_remote(draft_revision=None,
                                      job={"id": "job-1", "kind": "prepare", "status": "failed",
                                           "stage": "media", "progress": 0.4, "attempts": 1,
                                           "error": ENGINE_HOLD})
    project = api_client.get(f"/api/v2/shorts/{pid}").json()["project"]
    assert project["status"] == "failed" and project["error"] == ENGINE_HOLD
    # a draft-scoped job with any other media error: still failed
    client_fake.remote = _held_remote(job={"id": "job-2", "kind": "structured_draft", "status": "failed",
                                           "stage": "media", "progress": 0.4, "attempts": 1,
                                           "error": "no media"})
    project = api_client.get(f"/api/v2/shorts/{pid}").json()["project"]
    assert project["status"] == "failed" and project["error"] == svc.FAILED_MESSAGE
    # the capacity marker on a render job: still failed, not quietly ready
    client_fake.remote = _held_remote(job={"id": "job-3", "kind": "render", "status": "failed",
                                           "stage": "media", "progress": 0.4, "attempts": 1,
                                           "error": ENGINE_HOLD})
    project = api_client.get(f"/api/v2/shorts/{pid}").json()["project"]
    assert project["status"] == "failed" and project["error"] == ENGINE_HOLD


def test_api_create_from_news_and_detail(api_client, article, client_fake):
    r = api_client.post("/api/v2/shorts/from-news", json={"article_id": article.id})
    assert r.status_code == 201, r.text
    pid = r.json()["project"]["id"]
    d = api_client.get(f"/api/v2/shorts/{pid}")
    assert d.status_code == 200
    body = d.json()
    assert body["project"]["status"] == "ready"
    assert body["links"] == {}
    client_fake.remote = {"status": "done", "output_version": "a1b2c3d4e5f6",
                          "outputs": {"final.mp4": True}, "job": {"kind": "render", "status": "done"}}
    links = api_client.get(f"/api/v2/shorts/{pid}").json()["links"]
    assert links == {kind: f"/api/v2/shorts/{pid}/{kind}?version=a1b2c3d4e5f6"
                     for kind in ("video", "thumbnail", "export", "mp4")}
    listing = api_client.get("/api/v2/shorts").json()
    assert listing["configured"] is True and len(listing["projects"]) == 1


def test_api_batch_creates_one_short_per_story(api_client, db, client_fake):
    ids = []
    for i in range(3):
        a = ArticleRow(url=f"https://news.example/{i}", provider="gdelt", title=f"Story {i}", summary="A source summary.")
        db.add(a)
        db.commit()
        db.refresh(a)
        ids.append(a.id)
    r = api_client.post("/api/v2/shorts/from-news/batch", json={"article_ids": ids + [999]})
    assert r.status_code == 201, r.text
    body = r.json()
    assert len(body["created"]) == 3
    assert len(body["skipped"]) == 1 and body["skipped"][0]["article_id"] == 999


def test_api_messages_render_retry_cancel(api_client, article, client_fake):
    pid = api_client.post("/api/v2/shorts/from-news", json={"article_id": article.id}).json()["project"]["id"]
    m = api_client.post(f"/api/v2/shorts/{pid}/messages", json={"text": "make it shorter"})
    assert m.status_code == 200
    assert client_fake.messages[0][1] == "make it shorter"
    url = f"/api/v2/shorts/{pid}/render"
    for payload in ({}, {"quality": "draft"}, {"draft_revision": ""}, {"draft_revision": "x" * 64}):
        assert api_client.post(url, json=payload).status_code == 422
    assert api_client.post(url).status_code == 422
    assert client_fake.rendered == []
    rev = "a" * 64
    assert api_client.post(url, json={"quality": "draft", "draft_revision": rev}).status_code == 200
    assert client_fake.rendered == [("remote-1", "draft", rev)]
    assert api_client.post(f"/api/v2/shorts/{pid}/retry").status_code == 200
    assert client_fake.retried == ["remote-1"]
    assert api_client.post(f"/api/v2/shorts/{pid}/cancel").status_code == 200
    assert client_fake.cancelled == ["remote-1"]


def test_shorts_routes_fail_closed_without_a_session(api_client):
    anon = api_client
    anon.cookies.clear()
    for method, path in (("get", "/api/v2/shorts"), ("post", "/api/v2/shorts/from-news"),
                         ("get", "/api/v2/shorts/1"), ("get", "/api/v2/shorts/1/video"),
                         ("get", "/api/v2/shorts/1/export")):
        kw = {"json": {"article_id": 1}} if method == "post" else {}
        r = getattr(anon, method)(path, **kw)
        assert r.status_code == 401, f"{method} {path} -> {r.status_code}"


def test_shorts_routes_fail_closed_when_disabled(db, client_fake, monkeypatch):
    from app.factory import create_app
    from app.shorts import client as client_mod
    monkeypatch.setattr(client_mod, "_client", client_fake)
    monkeypatch.setenv("SHORTS_SYNC_ENABLED", "false")
    monkeypatch.setenv("SHORTS_API_TOKEN", "test-token")
    monkeypatch.delenv("SHORTS_STUDIO_ENABLED", raising=False)
    monkeypatch.setenv("AUTH_USERNAME", "admin")
    monkeypatch.setenv("AUTH_PASSWORD", "test-password")
    with TestClient(create_app(start_scheduler=False)) as c:
        c.post("/api/auth/login", json={"username": "admin", "password": "test-password"})
        assert c.get("/api/v2/shorts").status_code == 503
        assert c.post("/api/v2/shorts/from-news", json={"article_id": 1}).status_code == 503


def test_done_status_needs_a_current_artifact_not_a_stale_file():
    assert svc.map_remote({"outputs": {"final.mp4": True},
                           "job": {"status": "running", "stage": "render"}})["status"] == "rendering"
    assert svc.map_remote({"outputs": {"final.mp4": True},
                           "job": {"status": "failed", "error": "x"}})["status"] == "failed"
    assert svc.map_remote({"outputs": {"final.mp4": True}, "job": {"status": "done", "kind": "render"}})["status"] == "done"
    assert svc.map_remote({"outputs": {"final.mp4": True}, "job": {"status": "done", "kind": "prepare"}})["status"] == "ready"


def test_visual_source_is_forwarded(db, article, client_fake):
    row = svc.create_from_article(db, article.id, client_fake, visual_source="ai")
    assert row.id
    assert client_fake.created[0]["visual_source"] == "ai"


def test_from_news_api_validates_visual_source(api_client, article):
    r = api_client.post("/api/v2/shorts/from-news", json={"article_id": article.id, "visual_source": "nope"})
    assert r.status_code == 422
    r = api_client.post("/api/v2/shorts/from-news", json={"article_id": article.id, "visual_source": "ai"})
    assert r.status_code == 201


def test_client_and_proxy_pass_416_with_content_range(api_client, article, client_fake, monkeypatch):
    import httpx
    from app.shorts.client import ShortsClient

    def handler(request):
        assert request.headers["authorization"] == "Bearer t"
        assert request.headers["range"] == "bytes=50-60"
        return httpx.Response(416, headers={"content-range": "bytes */10"})

    c = ShortsClient(base_url="http://fixture", token="t", transport=httpx.MockTransport(handler),
                     env={"SHORTS_ALLOW_HTTP": "true"})
    r = c.video("pid", "bytes=50-60")
    assert r.status_code == 416 and r.headers["content-range"] == "bytes */10"

    pid = api_client.post("/api/v2/shorts/from-news", json={"article_id": article.id}).json()["project"]["id"]
    client_fake.video = lambda _pid, range_header="", version="": httpx.Response(416, headers={"content-range": "bytes */10"})
    r = api_client.get(f"/api/v2/shorts/{pid}/video?version=a1b2c3d4e5f6", headers={"range": "bytes=50-60"})
    assert r.status_code == 416 and r.headers["content-range"] == "bytes */10"



def test_lost_create_response_reconciles_without_another_submission(db, article, client_fake):
    requests = []

    def accepted_but_timed_out(payload, operation_id):
        requests.append(operation_id)
        raise ShortsError("timeout", 502)

    client_fake.create_news_short = accepted_but_timed_out
    row = svc.create_from_article(db, article.id, client_fake)
    assert row.status == "creating" and row.remote_project_id is None
    with pytest.raises(svc.ShortsServiceError) as duplicate:
        svc.create_from_article(db, article.id, client_fake, force=True)
    assert duplicate.value.status_code == 409
    client_fake.creation_receipt = lambda key: {"project_id": "joined"} if key == requests[0] else None
    row = svc.reconcile_creation(db, row, client_fake)
    assert row.remote_project_id == "joined" and row.creation_request is None
    assert len(requests) == 1


def test_retry_uses_same_creation_key_after_uncertain_response(db, article, client_fake):
    requests = []

    def accepts_on_second_call(payload, operation_id):
        requests.append((payload, operation_id))
        if len(requests) == 1:
            raise ShortsError("timeout", 502)
        return {"project_id": "joined"}

    client_fake.create_news_short = accepts_on_second_call
    row = svc.create_from_article(db, article.id, client_fake)
    svc.retry(db, row, client_fake)
    assert row.status == "queued" and row.remote_project_id == "joined"
    assert len(requests) == 2 and requests[0] == requests[1]



def test_abandoned_reservation_becomes_explicitly_retryable_without_a_create(db, article, client_fake):
    from datetime import datetime, timedelta
    from uuid import uuid4
    from app.db.models import ShortsProjectRow
    row = ShortsProjectRow(article_id=article.id, title=article.title, status="creating",
                           creation_key=str(uuid4()), creation_request={"headline": article.title},
                           created_at=datetime.utcnow() - timedelta(minutes=2))
    db.add(row)
    db.commit()
    def missing(_):
        raise ShortsError("not found", 404)
    client_fake.creation_receipt = missing
    svc.reconcile_creation(db, row, client_fake)
    assert row.status == "creating" and row.error == svc.PENDING_RECEIPT and client_fake.created == []
    svc.retry(db, row, client_fake)
    assert row.status == "queued" and len(client_fake.created) == 1



def test_auth_proxy_streams_bounded_206_bytes(api_client, article, client_fake):
    import httpx
    from app.shorts.client import ShortsClient

    def handler(req):
        assert req.url.params["version"] == "a1b2c3d4e5f6"
        assert req.headers["range"] == "bytes=1-3"
        assert req.headers["accept-encoding"] == "identity"
        return httpx.Response(206, content=b"123", headers={"content-type": "video/mp4", "content-range": "bytes 1-3/10"})

    actual = ShortsClient(base_url="http://fixture", token="t", transport=httpx.MockTransport(handler),
                          env={"SHORTS_ALLOW_HTTP": "true"})
    client_fake.video = actual.video
    pid = api_client.post("/api/v2/shorts/from-news", json={"article_id": article.id}).json()["project"]["id"]
    response = api_client.get(f"/api/v2/shorts/{pid}/video?version=a1b2c3d4e5f6", headers={"range": "bytes=1-3"})
    assert response.status_code == 206 and response.content == b"123"
    assert response.headers["content-range"] == "bytes 1-3/10"
    assert response.headers["cache-control"] == "no-store"



def test_production_client_has_no_environment_only_http_or_alternate_origin():
    from app.shorts.client import ShortsClient, DEFAULT_URL
    for url in ("http://127.0.0.1:8001", "https://alternate.example", "https://shorts.izdrail.com:444"):
        with pytest.raises(ShortsError, match="approved HTTPS origin"):
            ShortsClient(env={"SHORTS_API_URL": url, "SHORTS_ALLOW_HTTP": "true"})
    assert ShortsClient(env={}).base_url == DEFAULT_URL


def test_only_confirmed_removal_is_terminal_and_releases_article(db, article, client_fake):
    row = svc.create_from_article(db, article.id, client_fake)
    def stale(_):
        raise ShortsError("not found", 404)
    client_fake.state = stale
    svc.sync_row(db, row, client_fake)
    assert row.status == "queued"
    def removed(_):
        raise ShortsError("removed", 410)
    client_fake.state = removed
    svc.sync_row(db, row, client_fake)
    assert row.status == "removed" and row.has_video == 0
    with pytest.raises(svc.ShortsServiceError) as error:
        svc.retry(db, row, client_fake)
    assert error.value.status_code == 410
    assert svc.create_from_article(db, article.id, client_fake).id != row.id


def test_pending_receipt_tombstone_cannot_silently_recreate(db, article, client_fake):
    from uuid import uuid4
    from app.db.models import ShortsProjectRow
    row = ShortsProjectRow(article_id=article.id, title=article.title, status="creating",
                           creation_key=str(uuid4()), creation_request={"headline": article.title})
    db.add(row)
    db.commit()
    def removed(_):
        raise ShortsError("removed", 410)
    client_fake.creation_receipt = removed
    svc.reconcile_creation(db, row, client_fake)
    assert row.status == "removed" and row.creation_request is None
    assert client_fake.created == []



def test_old_or_mixed_protocol_cannot_reserve_or_post(db, article):
    from uuid import uuid4
    import httpx
    from app.db.models import ShortsProjectRow
    from app.shorts.client import ShortsClient
    for caps in ({"atomic_creation_receipts": 1},
                 {"protocol_version": 2, "atomic_creation_receipts": 1, "draft_revisions": 1, "versioned_outputs": 1}):
        calls = []
        def handler(request):
            calls.append((request.method, request.url.path))
            return httpx.Response(200, json=caps)
        client = ShortsClient(base_url="http://fixture", token="test", transport=httpx.MockTransport(handler))
        with pytest.raises(svc.ShortsServiceError, match="does not support the required editorial protocol"):
            svc.create_from_article(db, article.id, client)
        with pytest.raises(ShortsError, match="does not support the required editorial protocol"):
            client.create_manual("Text", "script", str(uuid4()))
        assert calls == [("GET", "/api/integrate/capabilities")] * 2
        assert db.query(ShortsProjectRow).count() == 0


def test_stale_session_cannot_revive_confirmed_removal(db, article, client_fake):
    from sqlalchemy.orm import Session
    row = svc.create_from_article(db, article.id, client_fake)
    with Session(bind=db.get_bind()) as older:
        stale_row = svc.get_row(older, row.id)
        assert stale_row.status == "queued"
        svc.mark_removed(db, row)
        replacement = svc.create_from_article(db, article.id, client_fake)
        got = svc.sync_row(older, stale_row, client_fake, remote={"title": "Late answer", "status": "ready",
                          "job": {"status": "done", "kind": "prepare"}})
        assert got.status == "removed" and not got.has_video
        assert svc.get_row(older, replacement.id).status == "queued"



def test_mixed_existing_project_cannot_render_or_retry(api_client, article, client_fake, monkeypatch):
    import httpx
    from app.shorts.client import ShortsClient
    from app.shorts import router
    pid = api_client.post('/api/v2/shorts/from-news',json={'article_id':article.id}).json()['project']['id']
    old = {'protocol_version': 2, 'atomic_creation_receipts': 1, 'versioned_outputs': 1, 'draft_revisions': 1}
    for caps in (old, {**old,'protocol_version':3}):
        calls = []
        def remote(request):
            calls.append((request.method, request.url.path))
            return httpx.Response(200,json=caps)
        outbound = ShortsClient(base_url='http://fixture',token='fixture',transport=httpx.MockTransport(remote))
        api_client.app.dependency_overrides[router.shorts_client] = lambda: outbound
        render = api_client.post(f'/api/v2/shorts/{pid}/render',json={'draft_revision':'a'*64})
        retry = api_client.post(f'/api/v2/shorts/{pid}/retry')
        assert render.status_code == retry.status_code == 502
        assert calls == [('GET','/api/integrate/capabilities')]*2



def test_every_provider_capable_write_uses_revision_specific_endpoint():
    import httpx
    from uuid import uuid4
    from app.shorts.client import ShortsClient
    caps = {'protocol_version': 3, 'atomic_creation_receipts': 1, 'versioned_outputs': 1,
            'draft_revisions': 1, 'editorial_review': 1}
    operations = (
        ('/news-shorts', lambda c: c.create_news_short({'headline':'Example'},str(uuid4()))),
        ('/projects', lambda c: c.create_manual('Example','script',str(uuid4()))),
        ('/projects/p/draft', lambda c: c.draft_controls('p',{'kind':'visual','scene_id':'s1'})),
        ('/projects/p/messages', lambda c: c.message('p','replace the first illustration')),
        ('/projects/p/render', lambda c: c.render('p',draft_revision='a'*64)),
        ('/projects/p/retry', lambda c: c.retry('p')),
        ('/projects/p/cancel', lambda c: c.cancel('p')),
    )
    for expected, operation in operations:
        for handshake in ({**caps,'protocol_version':2}, {k:v for k,v in caps.items() if k!='editorial_review'}, caps):
            requests = []
            def emulate(req):
                requests.append((req.method, req.url.path))
                if req.method == 'GET':
                    return httpx.Response(200,json=handshake)
                # The peer has changed to v2. It has none of the v3 paths.
                return httpx.Response(404)
            client=ShortsClient(base_url='http://fixture',token='x',transport=httpx.MockTransport(emulate))
            with pytest.raises(ShortsError):
                operation(client)
            check = [('GET','/api/integrate/capabilities')]
            if handshake==caps:
                check.append(('POST','/api/integrate/v3'+expected))
            assert requests==check


@pytest.fixture
def headline_only(db):
    from datetime import datetime
    row = ArticleRow(url="https://news.google.com/rss/articles/opaque", provider="google_news",
                     title="The annual garden bird count", source="The Daily Observer",
                     published_at=datetime(2026, 12, 14, 12, 0), summary=None)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


SOURCE_REVIEW = {"summary": "Observers counted garden birds for one hour.\nThe survey ran in December.",
                 "publisher_url": "https://observer.example/science/garden-bird-count", "publisher_confirmed": True}


def test_source_review_persists_only_in_linked_short(api_client, db, headline_only, client_fake):
    article = api_client.get(f"/api/v2/news/articles/{headline_only.id}").json()["article"]
    assert article["shorts_source_review"] == {"summary": True, "publisher_url": True}
    missing = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id})
    assert missing.status_code == 422 and "Review the source" in missing.json()["detail"]
    assert not client_fake.created and not db.query(ShortsProjectRow).count()
    r = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id, "source_revision": story_revision(headline_only), "source_review": SOURCE_REVIEW})
    assert r.status_code == 201, r.text
    project = r.json()["project"]
    pair = {"description": SOURCE_REVIEW["summary"].replace("\n", " "), "source_url": SOURCE_REVIEW["publisher_url"],
            "headline": headline_only.title, "source_name": headline_only.source, "published_at": "2026-12-14"}
    assert project["article_id"] == headline_only.id
    assert {key: project[key] for key in pair} == pair
    assert {key: client_fake.created[0][key] for key in pair} == pair
    assert client_fake.created[0]["auto_render"] is False and not client_fake.rendered
    db.refresh(headline_only)
    assert headline_only.summary is None and headline_only.url == article["url"]
    reopened = api_client.get(f"/api/v2/shorts/{project['id']}").json()
    assert {key: reopened["project"][key] for key in pair} == pair
    assert reopened["links"] == {}
    duplicate = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id, "source_revision": story_revision(headline_only), "source_review": SOURCE_REVIEW})
    assert duplicate.status_code == 409 and len(client_fake.created) == 1


@pytest.mark.parametrize("url", ["http://observer.example/article", "https://127.0.0.1/article",
                                  "https://u@observer.example/article", "https://news.google.com/rss/articles/opaque",
                                  "https://localhost/article", "https://[::1]/article",
                                  "https://observer.example/#section", "https://observer.example:444/article",
                                  "https://observer.example/%20article\x00", "https://bad_domain.test/article"])
def test_invalid_source_url_rejected_before_creation(api_client, db, headline_only, client_fake, url):
    response = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id, "source_revision": story_revision(headline_only),
                               "source_review": {**SOURCE_REVIEW, "publisher_url": url}})
    assert response.status_code == 422
    assert not client_fake.created and not db.query(ShortsProjectRow).count()


@pytest.mark.parametrize("summary", ["  ", "<b>Article</b>", "Read https://observer.example/source", "a" * 1201, "line\u202e"])
def test_bad_summary_never_starts_a_short(api_client, db, headline_only, client_fake, summary):
    response = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id, "source_revision": story_revision(headline_only),
                              "source_review": {**SOURCE_REVIEW, "summary": summary}})
    assert response.status_code == 422
    assert not client_fake.created and not db.query(ShortsProjectRow).count()


def test_metadata_cannot_override_attribution_or_enable_auto_render(api_client, db, headline_only, client_fake):
    for body in ({"source_review": {**SOURCE_REVIEW, "headline": "Override"}},
                 {"source_review": SOURCE_REVIEW, "auto_render": True}):
        response = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id, "source_revision": story_revision(headline_only), **body})
        assert response.status_code == 422
    assert not client_fake.created and not db.query(ShortsProjectRow).count()


def test_batch_skips_incomplete_stories_for_review(api_client, db, article, headline_only, client_fake):
    r = api_client.post("/api/v2/shorts/from-news/batch", json={"article_ids": [article.id, headline_only.id]})
    assert r.status_code == 201
    result = r.json()
    assert [project["article_id"] for project in result["created"]] == [article.id]
    assert [item["article_id"] for item in result["skipped"] if item["needs_source_review"]] == [headline_only.id]
    assert len(client_fake.created) == 1


def test_receipt_retries_exact_reviewed_summary_and_url(db, headline_only, client_fake):
    requests = []

    def uncertain(payload, operation_id):
        requests.append((payload, operation_id))
        if len(requests) == 1:
            raise ShortsError("timeout", 502)
        return {"project_id": "same-review"}

    client_fake.create_news_short = uncertain
    row = svc.create_from_article(db, headline_only.id, client_fake,
                                  source_revision=story_revision(headline_only),
                                  source_review=(SOURCE_REVIEW["summary"], SOURCE_REVIEW["publisher_url"], True))
    assert row.status == "creating" and row.creation_request["source_url"] == SOURCE_REVIEW["publisher_url"]
    headline_only.summary = "New feed content, not the reviewed summary."
    db.commit()
    svc.retry(db, row, client_fake)
    assert requests[0] == requests[1]
    assert row.description == SOURCE_REVIEW["summary"].replace("\n", " ") and row.creation_request is None


def test_stale_snapshot_cannot_mix_new_headline_with_old_review(api_client, db, headline_only, client_fake):
    detail = api_client.get(f"/api/v2/news/articles/{headline_only.id}").json()["article"]
    revision = detail["shorts_source_revision"]
    assert len(revision) == 64
    headline_only.title = "Corrected headline"
    db.commit()
    r = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id,
                        "source_revision": revision, "source_review": SOURCE_REVIEW})
    assert r.status_code == 412 and "story changed" in r.json()["detail"]
    assert not db.query(ShortsProjectRow).count() and not client_fake.created


def test_review_requires_snapshot_and_explicit_same_publisher_confirmation(api_client, db, headline_only, client_fake):
    for opts in ({"source_review": SOURCE_REVIEW},
                 {"source_review": {**SOURCE_REVIEW, "publisher_confirmed": False},
                  "source_revision": story_revision(headline_only)},
                 {"source_review": {**SOURCE_REVIEW, "publisher_confirmed": "true"},
                  "source_revision": story_revision(headline_only)}):
        r = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id, **opts})
        assert r.status_code == 422
    assert not db.query(ShortsProjectRow).count() and not client_fake.created


def test_confirmed_review_cannot_swap_the_known_publisher(api_client, db, headline_only, client_fake):
    headline_only.url = "https://www.observer.example/articles/bird-count"
    db.commit()
    r = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id,
                        "source_revision": story_revision(headline_only),
                        "source_review": {**SOURCE_REVIEW, "publisher_url": "https://different.example/bird-count"}})
    assert r.status_code == 422 and "same publisher" in r.json()["detail"]
    assert not db.query(ShortsProjectRow).count() and not client_fake.created


def test_existing_short_recovery_is_local_private_and_does_not_sync(api_client, db, headline_only, client_fake, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("read-only recovery and capability must not reach the peer")
    monkeypatch.setattr(client_fake, "state", fail)
    monkeypatch.setattr(client_fake, "require_creation_protocol", fail)
    monkeypatch.setattr(client_fake, "creation_receipt", fail, raising=False)
    assert api_client.get("/api/v2/shorts/capabilities").json()["mode"] == "verified_legacy"
    path = f"/api/v2/shorts/from-news/{headline_only.id}/existing"
    assert api_client.get(path).json() == {"project": None}
    row = ShortsProjectRow(article_id=headline_only.id, title="Existing Short", status="creating")
    db.add(row)
    db.commit()
    response = api_client.get(path)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json() == {"project": {"id": row.id, "status": "creating"}}
    row.status = "removed"
    db.commit()
    assert api_client.get(path).json() == {"project": None}
    api_client.cookies.clear()
    assert api_client.get(path).status_code == 401
    assert api_client.get("/api/v2/shorts/capabilities").status_code == 401


def test_existing_short_prefers_active_duplicate_over_newer_terminal(api_client, db, headline_only, client_fake):
    active = ShortsProjectRow(article_id=headline_only.id, title="Active older Short", status="creating")
    newer = ShortsProjectRow(article_id=headline_only.id, title="Newer failed Short", status="failed")
    removed = ShortsProjectRow(article_id=headline_only.id, title="Newest removed Short", status="removed")
    db.add_all([active, newer, removed])
    db.commit()
    assert active.id < newer.id < removed.id
    endpoint = f"/api/v2/shorts/from-news/{headline_only.id}/existing"
    conflict = api_client.post("/api/v2/shorts/from-news", json={"article_id": headline_only.id})
    assert conflict.status_code == 409 and f"project {active.id}" in conflict.json()["detail"]
    assert api_client.get(endpoint).json()["project"] == {"id": active.id, "status": "creating"}
    active.status = "done"
    db.commit()
    assert api_client.get(endpoint).json()["project"] == {"id": newer.id, "status": "failed"}
    assert not client_fake.created


def test_managed_chat_uses_only_the_linked_peer_project(api_client, article, client_fake, monkeypatch):
    remote_hits = []
    def chat(pid):
        remote_hits.append(pid)
        return {'queued': 0, 'running': 0, 'older_messages': False,
                'messages': [{'id': 1,'role':'assistant','kind':'text','text':'Draft help'}]}
    monkeypatch.setattr(client_fake, 'managed_chat', chat, raising=False)
    project = api_client.post('/api/v2/shorts/from-news', json={'article_id': article.id}).json()['project']
    url = f"/api/v2/shorts/{project['id']}/chat"
    response = api_client.get(url)
    assert response.status_code == 200
    assert response.headers['cache-control'] == 'no-store'
    assert response.json()['messages'][0]['text'] == 'Draft help'
    assert remote_hits == [project['remote_project_id']]
    assert api_client.get('/api/v2/shorts/99999/chat').status_code == 404
    api_client.cookies.clear()
    assert api_client.get(url).status_code == 401
    assert remote_hits == [project['remote_project_id']]


def test_parity_render_downloads_are_named_allowlisted_and_exactly_versioned(api_client, article, client_fake, monkeypatch):
    import httpx
    pid = api_client.post('/api/v2/shorts/from-news', json={'article_id':article.id}).json()['project']['id']
    calls = []
    def file(remote_id, kind, version):
        calls.append((remote_id, kind, version))
        return httpx.Response(200, content=b'one caption')
    monkeypatch.setattr(client_fake, 'render_file', file, raising=False)
    client_fake.remote.update(output_version='abc123def456', outputs={'final.mp4': True, 'captions.srt': True})
    detail = api_client.get(f'/api/v2/shorts/{pid}').json()
    links = detail['links']
    target = links['captions']
    assert 'metadata' not in links and 'report' not in links
    assert api_client.get(target.split('?')[0]).status_code == 422
    assert api_client.get(target.replace('captions', 'unapproved')).status_code == 404
    response = api_client.get(target)
    assert response.content == b'one caption'
    assert response.headers['content-disposition'] == 'attachment; filename="captions.srt"'
    assert response.headers['x-content-type-options'] == 'nosniff'
    assert calls == [('remote-1','captions','abc123def456')]


def test_paired_engine_visual_hold_and_explicit_second_retry(db, article, monkeypatch):
    """Opt-in: real Trending client + API and real engine API + queue. Only image I/O is doubled."""
    import json
    import os
    import subprocess
    from pathlib import Path

    import httpx

    from app.db.models import ShortsProjectRow
    from app.factory import create_app
    from app.shorts import client as client_mod

    engine_dir, engine_python, script = (os.getenv(key) for key in (
        "PAIRED_SHORTS_ENGINE_DIR", "PAIRED_SHORTS_ENGINE_PYTHON", "PAIRED_SHORTS_ENGINE_RUNNER"))
    if not all((engine_dir, engine_python, script)):
        pytest.skip("set PAIRED_SHORTS_ENGINE_DIR, PAIRED_SHORTS_ENGINE_PYTHON and PAIRED_SHORTS_ENGINE_RUNNER")
    with subprocess.Popen([engine_python, str(Path(script).resolve())], cwd=engine_dir,
                          env={**os.environ, "PYTHONPATH": engine_dir}, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as engine:
        try:
            pid = json.loads(engine.stdout.readline())["pid"]
            calls = []

            def through_engine(request):
                calls.append((request.method, request.url.path))
                engine.stdin.write(json.dumps({"method": request.method, "path": request.url.raw_path.decode(),
                                              "headers": dict(request.headers),
                                              "content": request.content.decode()}) + "\n")
                engine.stdin.flush()
                envelope = json.loads(engine.stdout.readline())
                return httpx.Response(envelope["status"], json=envelope["response"])

            from app.shorts.client import ShortsClient
            paired = ShortsClient("http://engine.invalid", token="test-integration-token-0123456789abcdef", transport=httpx.MockTransport(through_engine))
            # The same throwaway bearer used by the engine's integration tests.
            assert paired.configured()
            monkeypatch.setattr(client_mod, "_client", paired)
            for name, value in {"SHORTS_SYNC_ENABLED": "false", "SHORTS_STUDIO_ENABLED": "true",
                                "SHORTS_API_TOKEN": "fixture", "AUTH_USERNAME": "admin",
                                "AUTH_PASSWORD": "test-password"}.items():
                monkeypatch.setenv(name, value)
            row = ShortsProjectRow(remote_project_id=pid, title="Fixture", status="ready", article_id=article.id)
            db.add(row)
            db.commit()
            with TestClient(create_app(start_scheduler=False)) as trending:
                assert trending.post("/api/auth/login", json={"username": "admin", "password": "test-password"}).status_code == 200
                route = f"/api/v2/shorts/{row.id}"
                before = trending.get(route).json()["remote"]
                revision = before["draft_revision"]
                image = before["illustration_reviews"]["s02"]
                edit = {"kind": "visual", "scene_id": "s02", "draft_revision": revision}
                assert trending.post(route + "/draft", json=edit).status_code == 202
                held = trending.get(route).json()
                assert held["remote"]["job"]["hold"] == {"code": "image_capacity_visual", "scene_id": "s02"}
                assert held["project"]["status"] == "ready" and held["project"]["error"] == svc.IMAGE_RETRY_HELD
                assert held["remote"]["draft_revision"] == revision
                assert held["remote"]["illustration_reviews"]["s02"] == image
                assert held["remote"]["scenes"][0]["can_regenerate"] is True
                assert trending.post(route + "/draft", json=edit).status_code == 202
                ready = trending.get(route).json()
                assert ready["project"]["status"] == "ready" and not ready["project"]["error"]
                assert "hold" not in ready["remote"]["job"]
                new = ready["remote"]["illustration_reviews"]["s02"]
                assert new["asset_sha256"] != image["asset_sha256"] and new["decision"] == "pending"
                assert [path for method, path in calls if method == "POST"] == [f"/api/integrate/v3/projects/{pid}/capacity-visual"] * 2
        finally:
            engine.stdin.close()
            engine.wait(timeout=10)


@pytest.mark.parametrize("mode", ["legacy", "native"])
def test_chat_exact_engine_modes_preserve_single_draft_message(api_client, db, monkeypatch, mode):
    import json
    import os
    import subprocess
    import httpx
    from app.db.models import ShortsProjectRow
    from app.shorts import client as client_mod
    from app.shorts.client import ShortsClient

    worktree = os.getenv(f"CHAT_COMPAT_{mode.upper()}_ENGINE")
    python, runner = os.getenv("CHAT_COMPAT_ENGINE_PYTHON"), os.getenv("CHAT_COMPAT_ENGINE_RUNNER")
    if not all((worktree, python, runner)):
        pytest.skip("exact engine checkout/interpreter and chat bridge not configured")
    with subprocess.Popen([python, runner], cwd=worktree, env={**os.environ, "PYTHONPATH": worktree},
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as engine:
        try:
            pid = json.loads(engine.stdout.readline())["pid"]
            calls = []
            def through_engine(req):
                item = {"method": req.method, "path": req.url.raw_path.decode(), "headers": dict(req.headers),
                        "content": req.content.decode()}
                engine.stdin.write(json.dumps(item) + "\n")
                engine.stdin.flush()
                outcome = json.loads(engine.stdout.readline())
                calls.append((item, outcome))
                assert outcome["jobs"] == 0
                return httpx.Response(outcome["status"], json=outcome["data"])

            peer = ShortsClient("http://engine.invalid", token="test-integration-token-0123456789abcdef",
                                transport=httpx.MockTransport(through_engine))
            monkeypatch.setattr(client_mod, "_client", peer)
            row = ShortsProjectRow(remote_project_id=pid, title="Fixture", status="ready")
            db.add(row)
            db.commit()
            route = f"/api/v2/shorts/{row.id}"
            history = api_client.get(route + "/chat")
            assert history.status_code == 200, history.text
            assert history.json().get("legacy", False) == (mode == "legacy")
            assert calls[0][1]["status"] == (404 if mode == "legacy" else 200)
            if mode == "legacy":
                assert calls[1][0]["path"].endswith("/state") and "project_controls_version" not in calls[1][1]["data"]
            assert api_client.post(route + "/messages", json={"text": "status"}).status_code == 200
            history = api_client.get(route + "/chat").json()
            if mode == "native":
                assert sum(item["role"] == "user" and item["text"] == "status" for item in history["messages"]) == 1
            else:
                assert history["legacy"] and history["messages"] == []
            posts = [item for item, _ in calls if item["method"] == "POST"]
            assert len(posts) == 1 and posts[0]["path"].endswith("/messages")
            assert json.loads(posts[0]["content"]) == {"text": "status"}
        finally:
            engine.stdin.close()
            engine.wait(timeout=10)


@pytest.mark.parametrize("case", ["auth", "outage", "transport", "project404", "new_engine404", "wrong_id", "gone_state", "malformed"])
def test_chat_failures_never_enable_legacy_send_only(api_client, db, monkeypatch, case):
    import httpx
    from app.db.models import ShortsProjectRow
    from app.shorts import client as client_mod
    from app.shorts.client import ShortsClient

    pid = "exact-test-project"
    paths = []
    def upstream(req):
        assert req.method == "GET"
        paths.append(req.url.path)
        if req.url.path.endswith("/chat"):
            if case == "transport":
                raise httpx.ReadTimeout("fixture disconnected", request=req)
            if case == "malformed":
                return httpx.Response(200, json={"messages": {}})
            status = {"auth": 401, "outage": 503}.get(case, 404)
            return httpx.Response(status, json={"detail": "No such project" if case == "project404" else "Not Found"})
        assert req.url.path.endswith("/state")
        if case == "gone_state":
            return httpx.Response(404, json={"detail": "Project no longer exists"})
        state = {"id": "wrong-project" if case == "wrong_id" else pid,
                 "protocol_version": 3, "editorial_review_required": True}
        if case == "new_engine404":
            state["project_controls_version"] = 1
        return httpx.Response(200, json=state)

    monkeypatch.setattr(client_mod, "_client", ShortsClient("http://engine.invalid", token="fixture",
                        transport=httpx.MockTransport(upstream)))
    row = ShortsProjectRow(remote_project_id=pid, title="Fixture", status="ready")
    db.add(row)
    db.commit()
    result = api_client.get(f"/api/v2/shorts/{row.id}/chat")
    assert result.status_code != 200 and "legacy" not in result.json()
    assert len(paths) == (2 if case in {"new_engine404", "wrong_id", "gone_state"} else 1)


def test_approval_route_is_authenticated_bound_and_fails_closed_on_old_peer(api_client, db, article, monkeypatch):
    import httpx
    from app.shorts import client as client_mod
    from app.shorts.client import ShortsClient
    caps = {'protocol_version': 3, 'atomic_creation_receipts': 1, 'versioned_outputs': 1,
            'draft_revisions': 1, 'editorial_review': 1}
    revision = 'a' * 64
    actions = []
    response = {'approved_revision': revision}

    def wire(req):
        actions.append((req.method, req.url.path))
        if req.method == 'GET':
            return httpx.Response(200, json=caps)
        if req.url.path.endswith('/approval'):
            return httpx.Response(200, json=response)
        return httpx.Response(404)

    monkeypatch.setattr(client_mod, '_client', ShortsClient('http://fixture', token='fixture', transport=httpx.MockTransport(wire)))
    row = ShortsProjectRow(remote_project_id='linked-id', article_id=article.id, title='Fixture', status='ready')
    db.add(row)
    db.commit()
    path = f'/api/v2/shorts/{row.id}'
    unauth = TestClient(api_client.app)
    assert unauth.post(path+'/approval', json={'draft_revision': revision}).status_code == 401
    assert api_client.post(path+'/approval', json={'draft_revision': revision, 'extra': True}).status_code == 422
    assert not actions
    for suffix in ('/approval', '/render', '/retry'):
        assert api_client.post(path+suffix, json={'draft_revision': revision}).status_code == 503
    assert actions == [('GET','/api/integrate/capabilities')]*3
    caps['draft_approval'] = 1
    actions.clear()
    got = api_client.post(path+'/approval', json={'draft_revision': revision})
    assert got.status_code == 200 and got.json() == response
    assert got.headers['cache-control'] == 'no-store'
    response['approved_revision'] = 'b'*64
    assert api_client.post(path+'/approval', json={'draft_revision': revision}).status_code == 502
    assert api_client.post(path+'/render', json={'draft_revision': revision}).status_code == 404
    assert api_client.post(path+'/retry').status_code == 404
    assert [r for m,r in actions if m == 'POST'] == [
        '/api/integrate/v3/projects/linked-id/approval', '/api/integrate/v3/projects/linked-id/approval',
        '/api/integrate/v3/projects/linked-id/approved-render', '/api/integrate/v3/projects/linked-id/approved-retry',
    ]


@pytest.mark.parametrize('peer', ['legacy', 'native'])
def test_news_approval_exact_engine_contract(api_client, db, article, monkeypatch, peer):
    import json
    import os
    from pathlib import Path
    import subprocess
    import httpx
    from app.shorts import client as client_mod
    from app.shorts.client import ShortsClient

    worktree = os.getenv(f'CHAT_COMPAT_{peer.upper()}_ENGINE')
    python = os.getenv('CHAT_COMPAT_ENGINE_PYTHON')
    if not worktree or not python:
        pytest.skip('provide exact review-qualified engine worktree and Python')
    helper = Path(__file__).parent / 'fixtures' / 'shorts_approval_peer.py'
    with subprocess.Popen([python, str(helper)], cwd=worktree, env={**os.environ, 'PYTHONPATH': worktree},
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            pid = json.loads(proc.stdout.readline())['pid']
            calls = []
            def wire(req):
                proc.stdin.write(json.dumps({'method': req.method, 'path': req.url.raw_path.decode(),
                    'headers': dict(req.headers), 'content': req.content.decode()}) + '\n')
                proc.stdin.flush()
                result = json.loads(proc.stdout.readline())
                calls.append((req.method, req.url.path, result['queued']))
                return httpx.Response(result['status'], json=result['data'])
            monkeypatch.setattr(client_mod, '_client', ShortsClient('http://fixture',
                token='test-integration-token-0123456789abcdef', transport=httpx.MockTransport(wire)))
            row = ShortsProjectRow(remote_project_id=pid, article_id=article.id, title='Fixture', status='ready')
            db.add(row)
            db.commit()
            path = f'/api/v2/shorts/{row.id}'
            current = api_client.get(path).json()['remote']
            revision = current['draft_revision']
            payload = {'draft_revision': revision}
            if peer == 'legacy':
                assert 'draft_approval' not in current
                assert api_client.post(path+'/approval', json=payload).status_code == 503
                assert api_client.post(path+'/render', json=payload).status_code == 503
                assert not [r for m,r,_ in calls if m == 'POST']
            else:
                assert current['draft_approval'] == {'required': True, 'eligible': True, 'approved_revision': None}
                assert api_client.post(path+'/render', json=payload).status_code == 409
                assert api_client.post(path+'/approval', json=payload).json() == {'approved_revision': revision}
                after = api_client.get(path).json()['remote']
                assert after['draft_revision'] == revision and after['draft_approval']['approved_revision'] == revision
                assert not any(q for _,_,q in calls)
                assert api_client.post(path+'/render', json=payload).status_code == 200
                assert calls[-1][1].endswith('/approved-render')
                assert calls[-1][2] == [[pid, 'render', {'project_id': pid, 'quality': 'standard', 'revision': revision}]]
        finally:
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0


def test_phase2_availability_distinguishes_verified_legacy_managed_and_failures(api_client, monkeypatch):
    import httpx
    from app.shorts import client as cm
    from app.shorts.client import ShortsClient, WORKSPACE_FEATURES
    base = {'protocol_version': 3, 'atomic_creation_receipts': 1, 'versioned_outputs': 1,
            'draft_revisions': 1, 'editorial_review': 1, 'visual_source': 'ai', 'workspace': 'single-admin'}
    managed = {**base, 'workspace_contract_version': 1, **dict.fromkeys(WORKSPACE_FEATURES, 1)}
    routes = []
    wire_status = 200
    payload = base
    def wire(req):
        routes.append(req.url.path)
        if wire_status == 599:
            raise httpx.ReadTimeout('fixture', request=req)
        return httpx.Response(wire_status, json=payload)
    monkeypatch.setattr(cm, '_client', ShortsClient('http://peer.invalid', token='fixture', transport=httpx.MockTransport(wire)))
    path = '/api/v2/shorts/capabilities'
    assert api_client.get(path).json()['mode'] == 'verified_legacy'
    payload = managed
    result = api_client.get(path).json()
    assert result['mode'] == 'verified_managed' and all(result['features'].values())
    payload = {**managed, 'draft_approval': False}
    assert api_client.get(path).json()['mode'] == 'unavailable'
    payload = {**base, 'managed_chat_history': 1}
    assert api_client.get(path).json()['mode'] == 'unavailable'
    for wire_status in (401, 404, 503, 599):
        assert api_client.get(path).json()['mode'] == 'unavailable'
    assert all(p == '/api/integrate/capabilities' for p in routes)
    prior = len(routes)
    monkeypatch.setenv('SHORTS_STUDIO_ENABLED', 'false')
    assert api_client.get(path).json()['mode'] == 'disabled' and len(routes) == prior


def test_dashboard_filters_counts_pagination_and_no_engine_state_calls(api_client, db, article, client_fake, monkeypatch):
    from datetime import datetime
    values = [
        dict(title='Alpha% story', status='ready', readiness='awaiting_review', article_id=article.id),
        dict(title='Alpha story', status='ready', readiness='ready_to_render'),
        dict(title='Finished', status='done', output_version='a1b2c3d4e5f6', thumbnail_ready=1, generated_at=datetime(2026,12,15,12)),
        dict(title='Cancelled', status='cancelled'),
    ]
    for item in values:
        db.add(ShortsProjectRow(**item, created_at=datetime(2026,12,14)))
    db.commit()
    monkeypatch.setattr(client_fake, 'state', lambda *a: pytest.fail('dashboard must not fan out to engine'))
    root = '/api/v2/shorts'
    lst = api_client.get(root, params={'status':'awaiting_review','q':'alpha%','article_id':article.id}).json()
    assert lst['total'] == 1 and lst['projects'][0]['title'] == 'Alpha% story'
    assert lst['counts'] == {'total':4, 'awaiting_review':1, 'ready_to_render':1, 'rendering':0,
                            'completed':1, 'failed':0, 'cancelled_or_removed':1}
    built = api_client.get(root, params={'generated_from':'2026-12-15','generated_to':'2026-12-15'}).json()['projects']
    assert len(built) == 1 and built[0]['thumbnail_url'].endswith('version=a1b2c3d4e5f6')
    assert len(api_client.get(root, params={'page':2,'page_size':2, 'created_to':'2026-12-14'}).json()['projects']) == 2
    assert api_client.get(root, params={'created_from':'2026-12-15','created_to':'2026-12-14'}).status_code == 422


def test_typed_batch_unknown_is_not_created_and_receipt_reopens_same_request(api_client, db, article, headline_only, client_fake, monkeypatch):
    from copy import deepcopy
    confirmed = ArticleRow(provider='fixture', title='Another news', url='https://example.org/other', summary='Known summary')
    db.add(confirmed)
    db.commit()
    send = client_fake.create_news_short
    submissions = []
    def wire(payload, key):
        submissions.append((deepcopy(payload), key))
        if payload['headline'] == article.title:
            raise ShortsError('no reply', 502)
        return send(payload, key)
    monkeypatch.setattr(client_fake, 'create_news_short', wire)
    r = api_client.post('/api/v2/shorts/from-news/batch', json={
        'article_ids':[article.id, confirmed.id, article.id, headline_only.id, 999999]})
    assert r.status_code == 201, r.text
    assert [x['state'] for x in r.json()['results']] == [
        'unknown_outcome','confirmed_linked','duplicate','source_review_required','definitively_rejected']
    assert len(r.json()['created']) == 1
    pending = db.get(ShortsProjectRow, r.json()['results'][0]['project_id'])
    assert pending.status == 'creating' and pending.creation_key and pending.creation_request == submissions[0][0]
    monkeypatch.setattr(client_fake, 'creation_receipt', lambda key: {'project_id':'reconciled-remote'}, raising=False)
    result = api_client.get(f'/api/v2/shorts/{pending.id}')
    assert result.json()['project']['remote_project_id'] == 'reconciled-remote'
    assert len(submissions) == 2


def test_mp4_download_uses_exact_version_and_range_not_zip_or_latest(api_client, db, article, client_fake, monkeypatch):
    import httpx
    from app.shorts.client import ShortsClient, MAX_MEDIA_BYTES
    calls = []
    version = 'a1b2c3d4e5f6'
    mode = 'ok'
    def wire(req):
        calls.append((req.url.path, req.url.params['version']))
        if mode == 'missing':
            return httpx.Response(404)
        if req.url.path.endswith('/export'):
            return httpx.Response(200, content=b'ZIP', headers={'content-type':'application/zip'})
        if mode == 'oversized':
            return httpx.Response(200, content=b'', headers={'content-type':'video/mp4','content-length':str(MAX_MEDIA_BYTES+1)})
        first = 0 if mode == 'mismatch' else 2
        return httpx.Response(206, content=b'XY', headers={'content-type':'video/mp4','content-range':f'bytes {first}-{first+1}/4'})
    peer = ShortsClient('http://peer.invalid', token='fixture', transport=httpx.MockTransport(wire))
    monkeypatch.setattr(client_fake, 'video', peer.video, raising=False)
    monkeypatch.setattr(client_fake, 'export_zip', peer.export_zip, raising=False)
    row = ShortsProjectRow(title='Fixture', status='done', remote_project_id='linked-id', article_id=article.id)
    db.add(row)
    db.commit()
    root = f'/api/v2/shorts/{row.id}'
    target = f'{root}/mp4?version={version}'
    assert TestClient(api_client.app).get(target).status_code == 401
    assert api_client.get(root+'/mp4').status_code == 422
    assert api_client.get(target,headers={'Range':'bytes=3-1'}).status_code == 400 and not calls
    clip = api_client.get(target, headers={'Range':'bytes=-2'})
    assert (clip.status_code, clip.content, clip.headers['content-type'], clip.headers['content-length']) == (206,b'XY','video/mp4','2')
    assert clip.headers['content-disposition'] == f'attachment; filename="short-{row.id}-{version}.mp4"'
    assert api_client.get(f'{root}/export?version={version}').content == b'ZIP'
    assert calls == [('/api/integrate/projects/linked-id/files/final.mp4',version),('/api/integrate/projects/linked-id/export',version)]
    mode = 'mismatch'
    assert api_client.get(target,headers={'Range':'bytes=2-3'}).status_code == 502
    mode = 'oversized'
    assert api_client.get(target).status_code == 502
    mode = 'missing'
    assert api_client.get(target).status_code == 404
    assert all(v == version for _,v in calls)


def test_shorts_admission_has_bounded_body_and_rate_limit(api_client, article, client_fake, monkeypatch):
    from app.shorts import admission
    monkeypatch.setitem(admission.LIMITS, 'create', 2)
    uri = '/api/v2/shorts/from-news/batch'
    too_big = api_client.post(uri, content=b'x'*(admission.MAX_BODY_BYTES+1))
    assert too_big.status_code == 413 and not client_fake.created
    assert api_client.post(uri, json={'article_ids':[article.id,99999]}).status_code == 201
    blocked = api_client.post(uri, json={'article_ids':[article.id]})
    assert blocked.status_code == 429 and int(blocked.headers['retry-after']) >= 1
    assert len(client_fake.created) == 1


def _wire_state(pid='p1', **kwargs):
    return dict(id=pid, title='Fixture', status='ready', created_at=1.0, updated_at=2.0,
                stages=[], draft_revision='a'*64, output_version=None, protocol_version=3,
                editorial_review_required=False, illustration_reviews={}, job=None, script=None,
                controls={'voice_key':'piper:fixture','voice_speed':1.0,'music':False,'music_volume':0.1,
                          'captions':False,'transitions':['auto']}, scenes=[], outputs={'final.mp4':False}) | kwargs


def test_phase2_rejects_wrong_or_incomplete_peer_and_sanitizes_failed_render(api_client, db, monkeypatch):
    import httpx
    from app.shorts import client as cm
    from app.shorts.client import ShortsClient
    job = {'id':'b'*12,'kind':'render','status':'failed','stage':'check','progress':.84,'attempts':1,
           'error':'private machine details from a fixture'}
    wire_state = _wire_state(job=job, diagnostic='private raw field')
    def read(req):
        assert req.url.path.endswith('/p1/state')
        return httpx.Response(200, json=wire_state)
    monkeypatch.setattr(cm, '_client', ShortsClient('http://peer.invalid', token='fixture', transport=httpx.MockTransport(read)))
    row = ShortsProjectRow(title='Saved', status='rendering', remote_project_id='p1')
    db.add(row)
    db.commit()
    path = f'/api/v2/shorts/{row.id}'
    data = api_client.get(path).json()
    assert data['peer_state'] == 'current' and data['remote']['status'] == 'ready'
    assert data['project']['status'] == 'failed' and data['project']['progress'] == .84
    assert data['project']['error'] == svc.FAILED_MESSAGE and not data['links']
    assert 'diagnostic' not in data['remote'] and 'private machine' not in str(data)
    stamp = data['project']['mirror_checked_at']
    for wire_state in (_wire_state(pid='wrong'), _wire_state(job={'id':'b'*12,'status':'queued'}),
                       _wire_state(job={**job,'stage':'unknown'}), _wire_state(job={**job,'status':'xyz'}),
                       _wire_state(job={**job,'status':'done'}, status='done')):
        unavailable = api_client.get(path).json()
        assert unavailable['peer_state'] == 'unavailable' and unavailable['remote'] == {}
        assert unavailable['project']['status'] == 'failed' and unavailable['project']['mirror_checked_at'] == stamp


def test_concurrent_old_observation_cannot_overwrite_or_return_fresh_after_newer_commit(db):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from app.db.session import SessionLocal
    ready, release = Event(), Event()
    row = ShortsProjectRow(title='Fixture', status='preparing', remote_project_id='linked-id')
    db.add(row)
    db.commit()
    row_id = row.id
    old = {'job':{'status':'running','kind':'prepare','stage':'voice','progress':.5},'title':'Old snapshot'}
    newer = {'job':{'status':'done','kind':'prepare','stage':'done','progress':1.0},'title':'Newest snapshot'}
    class Old:
        def state(self, pid):
            assert pid == 'linked-id'
            ready.set()
            assert release.wait(5)
            return old
    def read_old():
        with SessionLocal() as session:
            obj, remote, validity = svc.observe_project(session, svc.get_row(session,row_id), Old())
            return obj.status, obj.title, remote, validity
    with ThreadPoolExecutor(max_workers=1) as worker:
        pending = worker.submit(read_old)
        try:
            assert ready.wait(5)
            with SessionLocal() as session:
                row2 = svc.get_row(session,row_id)
                assert svc.observe_project(session,row2,None,remote=newer)[2] == 'current'
        finally:
            release.set()
        assert pending.result(timeout=6) == ('ready','Newest snapshot',{},'stale')
    db.refresh(row)
    assert row.mirror_sequence == 1 and row.status == 'ready'


def test_media_stream_closes_upstream_on_disconnect_and_short_read():
    import asyncio
    from app.shorts.router import _proxy
    class Stream:
        status_code = 200
        headers = {'content-length':'3'}
        def __init__(self): self.closed=False
        def iter_bytes(self, **_kw): yield b'x'
        def close(self): self.closed=True
    for disconnect in (True, False):
        stream=Stream()
        response=_proxy(stream,'video/mp4')
        async def recv():
            if disconnect:
                return {'type':'http.disconnect'}
            await asyncio.sleep(5)
            return {'type':'http.disconnect'}
        async def send(_message): pass
        try:
            asyncio.run(response({'type':'http','asgi':{'spec_version':'2.3'},'method':'GET'},recv,send))
        except (OSError, BaseExceptionGroup) as exc:
            assert not disconnect and 'Media body ended early' in repr(exc)
        assert stream.closed


def test_exact_paired_retained_mp4_bytes_equal_the_same_version_zip(api_client, db, monkeypatch):
    import base64
    from io import BytesIO
    import json
    import os
    from pathlib import Path
    import subprocess
    from zipfile import ZipFile
    import httpx
    from app.shorts import client as cm
    from app.shorts.client import ShortsClient
    work = os.getenv('CHAT_COMPAT_NATIVE_ENGINE')
    python = os.getenv('CHAT_COMPAT_ENGINE_PYTHON')
    if not work or not python:
        pytest.skip('provide the exact managed engine fixture')
    driver = Path(__file__).parent/'fixtures'/'shorts_approval_peer.py'
    with subprocess.Popen([python,str(driver),'versioned-output'],cwd=work,env={**os.environ,'PYTHONPATH':work},
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        try:
            data = json.loads(proc.stdout.readline())
            def wire(req):
                proc.stdin.write(json.dumps({'method':req.method,'path':req.url.raw_path.decode(),
                    'headers':dict(req.headers),'content':req.content.decode()})+'\n')
                proc.stdin.flush()
                result = json.loads(proc.stdout.readline())
                return httpx.Response(result['status'], headers=result['headers'],
                                      content=base64.b64decode(result['encoded']))
            monkeypatch.setattr(cm,'_client',ShortsClient('http://fixture',token='test-integration-token-0123456789abcdef',
                                                        transport=httpx.MockTransport(wire)))
            row = ShortsProjectRow(title='Synthetic',status='done',remote_project_id=data['pid'])
            db.add(row)
            db.commit()
            url = f'/api/v2/shorts/{row.id}'
            read = api_client.get(url).json()
            assert read['project']['output_version'] == data['versions'][-1]
            assert read['project']['generated_at'] and read['project']['thumbnail_url'] is None
            assert 'thumbnail' not in read['links']  # fixture has no thumbnail file
            older = data['versions'][0]
            mp4 = api_client.get(f'{url}/mp4?version={older}')
            bundle = api_client.get(f'{url}/export?version={older}')
            assert mp4.status_code == bundle.status_code == 200
            assert ZipFile(BytesIO(bundle.content)).read('final.mp4') == mp4.content
            assert mp4.content.startswith(b'Synthetic media 1,')
            assert api_client.get(read['links']['video']).content.startswith(b'Synthetic media 2,')
            seek = api_client.get(f'{url}/mp4?version={older}', headers={'Range':'bytes=1-3'})
            assert seek.status_code == 206 and seek.content == mp4.content[1:4]
            assert api_client.get(f'{url}/mp4?version={"a"*12}').status_code == 404
        finally:
            proc.stdin.close()
            assert proc.wait(timeout=10) == 0


def test_legacy_illustration_requires_verified_legacy_while_managed_retry_never_uses_legacy_write(api_client, db, article, monkeypatch):
    import httpx
    from app.shorts import client as cm
    from app.shorts.client import ShortsClient, WORKSPACE_FEATURES
    base = {'protocol_version':3, 'atomic_creation_receipts':1, 'versioned_outputs':1, 'draft_revisions':1,
            'editorial_review':1, 'workspace':'single-admin', 'visual_source':'ai'}
    caps = base
    calls = []
    def wire(req):
        calls.append((req.method, req.url.path))
        if req.url.path.endswith('/capabilities'):
            return httpx.Response(200,json=caps)
        if req.url.path.endswith('/state'):
            return httpx.Response(200,json=_wire_state(pid='linked-id',editorial_review_required=True))
        return httpx.Response(202,json={'accepted':True})
    monkeypatch.setattr(cm,'_client',ShortsClient('http://fixture',token='fixture',transport=httpx.MockTransport(wire)))
    row = ShortsProjectRow(title='Fixture',status='ready',remote_project_id='linked-id',article_id=article.id)
    db.add(row)
    db.commit()
    url = f'/api/v2/shorts/{row.id}'
    p = {'draft_revision':'a'*64, 'scene_id':'s01'}
    assert api_client.post(url+'/draft',json={**p,'kind':'visual'}).status_code == 503
    assert not [c for c in calls if c[0] == 'POST']
    assert api_client.post(url+'/legacy-illustration',json=p).status_code == 202
    assert [c for c in calls if c[0] == 'POST'] == [('POST','/api/integrate/v3/projects/linked-id/draft')]
    caps = {**base,'workspace_contract_version':1,**dict.fromkeys(WORKSPACE_FEATURES,1)}
    calls.clear()
    assert api_client.post(url+'/legacy-illustration',json=p).status_code == 503
    assert api_client.post(url+'/draft',json={**p,'kind':'visual'}).status_code == 202
    assert [c for c in calls if c[0] == 'POST'] == [('POST','/api/integrate/v3/projects/linked-id/capacity-visual')]

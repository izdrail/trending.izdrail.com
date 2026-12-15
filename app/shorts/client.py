"""Server-to-server client for the Shorts Studio app (shorts.izdrail.com).

The Shorts app stays the single generation engine (LLM scripts, scene planning, TTS, images,
captions, HyperFrames render). Trending orchestrates it over its scoped integration API; no
pipeline code is duplicated here.

The production client is pinned to the official HTTPS Shorts origin, with no ambient proxy inheritance, no redirect following, generic error
messages (upstream detail is never forwarded), fixed expected content types for media, and the
feature is off unless SHORTS_STUDIO_ENABLED=true and exactly one token source resolves.

Env: SHORTS_API_URL (default https://shorts.izdrail.com), SHORTS_API_TOKEN or SHORTS_API_TOKEN_FILE, SHORTS_STUDIO_ENABLED,
SHORTS_SYNC_ENABLED (default true).
"""
from __future__ import annotations

import os
import re
from uuid import UUID
from urllib.parse import urlsplit
from typing import Optional

import httpx

from app.shorts.contracts import (Acknowledgement, DraftAccepted, History, PeerChat, PeerState, RenderAccepted, Voices)
from app.shorts.token import requested, resolve_token

DEFAULT_URL = "https://shorts.izdrail.com"
WORKSPACE_FEATURES = ("managed_projects", "managed_chat_history", "expanded_controls", "draft_approval",
                      "managed_visual_retry", "versioned_mp4", "zip_export")


def availability_payload(mode: str, capabilities: dict | None = None) -> dict:
    if mode == "verified_managed":
        features = {key: capabilities[key] == 1 for key in WORKSPACE_FEATURES}
    else:
        features = {key: mode == "verified_legacy" and key in ("managed_projects", "versioned_mp4", "zip_export")
                    for key in WORKSPACE_FEATURES}
    return {"version": 1, "mode": mode, "configured": mode in ("verified_legacy", "verified_managed"),
            "features": features}
MAX_MEDIA_BYTES = 256 * 1024 * 1024
MAX_JSON_BYTES = 2 * 1024 * 1024
MEDIA_TYPES = {"video": "video/mp4", "thumbnail": "image/jpeg", "illustration": "image/jpeg", "export": "application/zip", "captions": "text/plain",
               "metadata": "application/json", "report": "text/markdown"}


class ShortsError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class ShortsProtocolError(ShortsError):
    pass


class ShortsChatHistoryMissing(ShortsError):
    """Exact FastAPI route-missing response, not a project lookup or transport error."""


def enabled(env: Optional[dict] = None) -> bool:
    e = env if env is not None else os.environ
    return requested(e) and bool(resolve_token(e))


class ShortsClient:
    def __init__(self, base_url: Optional[str] = None, token: Optional[str] = None,
                 timeout: float = 8.0, transport: Optional[httpx.BaseTransport] = None,
                 env: Optional[dict] = None):
        e = env if env is not None else os.environ
        self.base_url = (base_url if base_url is not None
                         else e.get("SHORTS_API_URL", DEFAULT_URL)).rstrip("/")
        self.token = token if token is not None else resolve_token(e)
        injected_test = transport is not None and base_url is not None
        try:
            origin = urlsplit(self.base_url)
            _ = origin.port
            if ((not injected_test and self.base_url != DEFAULT_URL)
                    or origin.scheme not in ("https", "http") or not origin.hostname
                    or origin.username is not None or origin.password is not None
                    or origin.path or origin.query or origin.fragment):
                raise ValueError("invalid origin")
        except ValueError:
            raise ShortsError("Shorts Studio requires the approved HTTPS origin", 503) from None
        self._client = httpx.Client(timeout=httpx.Timeout(timeout, connect=min(3.0, timeout)), transport=transport, trust_env=False,
                                    follow_redirects=False,
                                    headers={"User-Agent": "trending-shorts-studio/1.0"})

    def configured(self) -> bool:
        return bool(self.token)

    def _request(self, method: str, path: str, headers: Optional[dict] = None,
                 ok_extra: tuple = (), **kw) -> httpx.Response:
        if not self.token:
            raise ShortsError("Shorts Studio credential is unavailable", 503)
        merged = {"Authorization": f"Bearer {self.token}", "Accept-Encoding": "identity", **(headers or {})}
        try:
            with self._client.stream(method, f"{self.base_url}{path}", headers=merged, **kw) as reply:
                if reply.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ShortsProtocolError("The Shorts app returned an unsupported response encoding.", 502)
                body = bytearray()
                for chunk in reply.iter_bytes(chunk_size=65536):
                    if len(body) + len(chunk) > MAX_JSON_BYTES:
                        raise ShortsProtocolError("The Shorts app returned an oversized response.", 502)
                    body.extend(chunk)
                r = httpx.Response(reply.status_code, content=bytes(body))
        except httpx.HTTPError:
            raise ShortsError("the Shorts app is unreachable", 502) from None
        if r.status_code in (301, 302, 303, 307, 308):
            raise ShortsError("the Shorts app answered with a redirect (refused)", 502)
        if r.status_code == 409 and path.endswith(("/render", "/retry", "/reviewed-render", "/reviewed-retry", "/approved-render", "/approved-retry", "/draft", "/review", "/approval")):
            try:
                detail = r.json().get("detail")
            except (ValueError, AttributeError):
                detail = None
            if detail == {"code": "draft_revision_changed"}:
                raise ShortsError("Draft changed. Reload and review it before generating.", 409)
            if detail == {"code": "visual_review_required"}:
                raise ShortsError("Review the current news illustrations before rendering.", 409)
            if detail == {"code": "draft_approval_required"}:
                raise ShortsError("Approve the current news draft before rendering.", 409)
            if detail == {"code": "draft_approval_busy"}:
                raise ShortsError("Wait for the current draft work to finish before approving it.", 409)
            if detail == {"code": "draft_approval_not_required"}:
                raise ShortsError("This project does not require news draft approval.", 409)
        if r.status_code >= 400 and r.status_code not in ok_extra:
            raise ShortsError(f"the Shorts app refused the request ({r.status_code})", r.status_code)
        return r

    # ---- integration API (scoped to integration-owned projects on the Shorts side) ----
    def creation_receipt(self, operation_id: str) -> dict:
        try:
            key = UUID(operation_id)
        except (ValueError, AttributeError, TypeError):
            raise ShortsProtocolError("The original Shorts operation key is invalid.", 502) from None
        response = self._request("GET", f"/api/integrate/creation-receipts/{key}")
        return self._creation_response(response, operation_id)

    @staticmethod
    def _creation_response(response: httpx.Response, operation_id: str) -> dict:
        try:
            result = response.json()
            if isinstance(result, dict) and result.get("project_id") == f"integrated-{UUID(operation_id).hex}":
                return {"project_id": result["project_id"]}
        except ValueError:
            pass
        raise ShortsProtocolError("The Shorts app returned an invalid creation receipt", 502)

    def require_editorial_protocol(self) -> dict:
        try:
            capabilities = self._request("GET", "/api/integrate/capabilities").json()
            required = {"protocol_version": 3, "atomic_creation_receipts": 1,
                        "versioned_outputs": 1, "draft_revisions": 1, "editorial_review": 1}
            if not isinstance(capabilities, dict) or any(type(capabilities.get(k)) is not int or capabilities[k] != v
                                                         for k, v in required.items()):
                raise ShortsError("The Shorts app does not support the required editorial protocol", 502)
            return capabilities
        except (ShortsError, ValueError):
            raise ShortsProtocolError("The Shorts app does not support the required editorial protocol or is unavailable", 502) from None

    def availability(self) -> dict:
        try:
            caps = self.require_editorial_protocol()
        except ShortsError:
            return availability_payload("unavailable")
        if caps.get("workspace") != "single-admin" or caps.get("visual_source") != "ai":
            return availability_payload("unavailable")
        if "workspace_contract_version" not in caps:
            if any(key in caps for key in WORKSPACE_FEATURES):
                return availability_payload("unavailable")
            return availability_payload("verified_legacy")
        if (type(caps["workspace_contract_version"]) is not int or caps["workspace_contract_version"] != 1
                or any(type(caps.get(key)) is not int or caps[key] != 1 for key in WORKSPACE_FEATURES)):
            return availability_payload("unavailable")
        return availability_payload("verified_managed", caps)

    def _editorial_post(self, path: str, *, require_approval: bool = False, require_capacity: bool = False,
                        **options) -> httpx.Response:
        """Use v3-only writes; old peers must not receive feature-dependent requests."""
        capabilities = self.require_editorial_protocol()
        marker = capabilities.get("draft_approval")
        if require_approval and (type(marker) is not int or marker != 1):
            raise ShortsProtocolError("News rendering requires a Shorts engine with draft approval support.", 503)
        marker = capabilities.get("managed_visual_retry")
        if require_capacity and (type(marker) is not int or marker != 1):
            raise ShortsProtocolError("This Shorts engine does not support capacity-held illustration retry.", 503)
        return self._request("POST", "/api/integrate/v3" + path, **options)

    def require_creation_protocol(self) -> None:
        self.require_editorial_protocol()

    def _create(self, path: str, payload: dict, operation_id: str) -> dict:
        try:
            response = self._editorial_post(path, json=payload, headers={"Idempotency-Key": operation_id})
        except ShortsError as exc:
            if exc.status_code == 404:
                raise ShortsProtocolError("The editorial write endpoint is unavailable. Retry the same request when the pair matches.", 502) from exc
            raise
        return self._creation_response(response, operation_id)

    def create_news_short(self, payload: dict, operation_id: str) -> dict:
        return self._create("/news-shorts", payload, operation_id)

    def create_manual(self, text: str, mode: str, operation_id: str) -> dict:
        return self._create("/projects", {"text": text, "mode": mode}, operation_id)

    def state(self, pid: str) -> dict:
        self._check_project_id(pid)
        response = self._request("GET", f"/api/integrate/projects/{pid}/state")
        try:
            state = PeerState.model_validate_json(response.content)
            if state.id != pid:
                raise ValueError("wrong linked project")
            return state.project_response()
        except ValueError:
            raise ShortsProtocolError("The Shorts app returned invalid project state.", 502) from None

    @staticmethod
    def _check_project_id(pid: str) -> None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", pid or ""):
            raise ShortsError("No linked Shorts project is available", 404)

    @staticmethod
    def _decode(response: httpx.Response, dto) -> dict:
        try:
            return dto.model_validate_json(response.content).model_dump()
        except ValueError:
            raise ShortsProtocolError("The Shorts app returned an invalid response.", 502) from None

    def message(self, pid: str, text: str) -> dict:
        self._check_project_id(pid)
        return self._decode(self._editorial_post(f"/projects/{pid}/messages", json={"text": text}), Acknowledgement)

    @staticmethod
    def _scene_path(pid: str, sid: str) -> str:
        if not re.fullmatch(r"[a-z0-9-]{1,64}", pid or "") or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", sid):
            raise ShortsError("No project illustration", 404)
        return f"/api/integrate/projects/{pid}/scenes/{sid}"

    def review_illustration(self, pid: str, sid: str, fields: dict) -> dict:
        path = self._scene_path(pid, sid).removeprefix("/api/integrate")
        return self._decode(self._editorial_post(path + "/review", json=fields), Acknowledgement)

    def illustration(self, pid: str, sid: str, asset: str) -> httpx.Response:
        if not re.fullmatch(r"[0-9a-f]{64}", asset):
            raise ShortsError("No project illustration", 404)
        return self._media(pid, "illustration", self._scene_path(pid, sid) + f"/illustration?asset={asset}")

    def managed_chat(self, pid: str) -> dict:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", pid or ""):
            raise ShortsError("No project chat is available", 404)
        response = self._request("GET", f"/api/integrate/projects/{pid}/chat", ok_extra=(404,))
        try:
            payload = response.json()
            if response.status_code == 404:
                if payload == {"detail": "Not Found"}:
                    raise ShortsChatHistoryMissing("Chat history route is not available", 404)
                raise ShortsError("Project chat is unavailable", 404)
            return PeerChat.model_validate(payload).model_dump()
        except ValueError:
            raise ShortsError("The Shorts app returned an invalid chat response", 502) from None

    def legacy_chat_available(self, pid: str) -> bool:
        state = self.state(pid)
        return (isinstance(state, dict) and state.get("id") == pid and state.get("protocol_version") == 3
                and isinstance(state.get("editorial_review_required"), bool)
                and "project_controls_version" not in state)

    def generation_history(self, pid: str) -> dict:
        self._check_project_id(pid)
        response = self._request("GET", f"/api/integrate/projects/{pid}/history")
        try:
            return History.model_validate_json(response.content).model_dump()
        except ValueError:
            raise ShortsProtocolError("The Shorts app returned invalid project history.", 502) from None

    def draft_controls(self, pid: str, fields: dict, *, require_capacity: bool = False) -> dict:
        self._check_project_id(pid)
        route = "capacity-visual" if require_capacity else "draft"
        return self._decode(self._editorial_post(f"/projects/{pid}/{route}", require_capacity=require_capacity,
                                                 json=fields), DraftAccepted)

    def legacy_illustration(self, pid: str, fields: dict) -> dict:
        self._check_project_id(pid)
        if self.availability()["mode"] != "verified_legacy" or not self.legacy_chat_available(pid):
            raise ShortsProtocolError("Legacy illustration regeneration requires the verified older Shorts engine.", 503)
        return self.draft_controls(pid, {**fields, "kind": "visual"})

    def public_voices(self, pid: str) -> dict:
        self._check_project_id(pid)
        return self._decode(self._request("GET", f"/api/integrate/projects/{pid}/voices"), Voices)

    def approve_draft(self, pid: str, revision: str, *, approving_admin: str) -> dict:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", pid or ""):
            raise ShortsError("No project draft is available", 404)
        response = self._editorial_post(f"/projects/{pid}/approval", require_approval=True,
                                        json={"draft_revision": revision, "approving_admin": approving_admin})
        try:
            receipt = response.json()
        except ValueError:
            receipt = None
        if receipt != {"approved_revision": revision}:
            raise ShortsProtocolError("Shorts did not confirm approval of this draft revision.", 502)
        return receipt

    def render(self, pid: str, quality: str = "standard", *, draft_revision: str, require_approval: bool = False) -> None:
        self._check_project_id(pid)
        route = "approved-render" if require_approval else "render"
        result = self._editorial_post(f"/projects/{pid}/{route}", require_approval=require_approval,
                                      json={"quality": quality, "draft_revision": draft_revision})
        self._decode(result, RenderAccepted)

    def retry(self, pid: str, *, require_approval: bool = False) -> None:
        self._check_project_id(pid)
        route = "approved-retry" if require_approval else "retry"
        result = self._decode(self._editorial_post(f"/projects/{pid}/{route}", require_approval=require_approval),
                              Acknowledgement)
        if result["ok"] is not True:
            raise ShortsProtocolError("The Shorts app did not confirm this retry.", 502)

    def cancel(self, pid: str) -> None:
        self._check_project_id(pid)
        result = self._decode(self._editorial_post(f"/projects/{pid}/cancel"), Acknowledgement)
        if result["ok"] is not True:
            raise ShortsError("No active Shorts job was cancelled.", 409)

    # ---- binary assets (fixed types; upstream content type is never trusted) ----
    def _media(self, pid: str, kind: str, path: str, range_header: str = "") -> httpx.Response:
        if not self.token:
            raise ShortsError("Shorts Studio is not configured", 503)
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", pid or ""):
            raise ShortsError("No project output is available", 404)
        headers = {"Authorization": f"Bearer {self.token}", "Accept-Encoding": "identity"}
        requested_range = None
        if range_header:
            match = re.fullmatch(r"bytes=([0-9]{0,10})-([0-9]{0,10})", range_header.strip())
            if not match or not any(match.groups()):
                raise ShortsError("Invalid byte range", 400)
            raw_start, raw_end = match.groups()
            start, end = (int(raw_start) if raw_start else None), (int(raw_end) if raw_end else None)
            if start is not None and end is not None and end < start:
                raise ShortsError("Invalid byte range", 400)
            if start is None and end == 0:
                raise ShortsError("Invalid byte range", 400)
            requested_range = start, end
            headers["Range"] = range_header.strip()
        try:
            request = self._client.build_request("GET", f"{self.base_url}{path}", headers=headers)
            response = self._client.send(request, stream=True)
        except httpx.HTTPError:
            raise ShortsError("the Shorts app is unreachable", 502) from None
        valid = False
        try:
            if response.headers.get("content-encoding", "identity").lower() != "identity":
                raise ShortsError("The Shorts app returned unsupported media encoding", 502)
            if kind == "video" and response.status_code == 416:
                content_range = response.headers.get("content-range", "")
                unsatisfied = re.fullmatch(r"bytes \*/([0-9]{1,10})", content_range)
                if requested_range and unsatisfied:
                    total = int(unsatisfied[1])
                    if total <= MAX_MEDIA_BYTES and (total == 0 or (requested_range[0] is not None
                                                                     and requested_range[0] >= total)):
                        valid = True
                        return response
            elif response.status_code == 200 or (kind == "video" and response.status_code == 206):
                if response.headers.get("content-type", "").split(";", 1)[0] == MEDIA_TYPES[kind]:
                    length = response.headers.get("content-length", "")
                    if re.fullmatch(r"[0-9]{1,10}", length) and 0 < int(length) <= MAX_MEDIA_BYTES:
                        if response.status_code == 200 and not requested_range and not response.headers.get("content-range"):
                            valid = True
                            return response
                        match = re.fullmatch(r"bytes ([0-9]{1,10})-([0-9]{1,10})/([0-9]{1,10})",
                                             response.headers.get("content-range", ""))
                        if response.status_code == 206 and match and requested_range:
                            first, last, size = map(int, match.groups())
                            start, end = requested_range
                            target = ((max(0, size - end), size - 1) if start is None
                                      else (start, min(size - 1, end) if end is not None else size - 1))
                            if ((first, last) == target and 0 <= first <= last < size <= MAX_MEDIA_BYTES
                                    and int(length) == last - first + 1):
                                valid = True
                                return response
            elif response.status_code in (404, 410, 413):
                raise ShortsError("No playable export is available", response.status_code)
            raise ShortsError("The Shorts app returned invalid media metadata", 502)
        finally:
            if not valid:
                response.close()

    @staticmethod
    def _version_suffix(version: str) -> str:
        if version and not re.fullmatch(r"[0-9a-f]{12}", version):
            raise ShortsError("Unknown render version", 404)
        return f"?version={version}" if version else ""

    def video(self, pid: str, range_header: str = "", version: str = "") -> httpx.Response:
        return self._media(pid, "video", f"/api/integrate/projects/{pid}/files/final.mp4" + self._version_suffix(version), range_header)

    def thumbnail(self, pid: str, version: str = "") -> httpx.Response:
        return self._media(pid, "thumbnail", f"/api/integrate/projects/{pid}/files/thumbnail.jpg" + self._version_suffix(version))

    def render_file(self, pid: str, kind: str, version: str) -> httpx.Response:
        name = {"captions": "captions.srt", "metadata": "metadata.json", "report": "report.md"}.get(kind)
        if not name or not version:
            raise ShortsError("No verified render file is available", 404)
        return self._media(pid, kind, f"/api/integrate/projects/{pid}/files/{name}" + self._version_suffix(version))

    def export_zip(self, pid: str, version: str = "") -> httpx.Response:
        return self._media(pid, "export", f"/api/integrate/projects/{pid}/export" + self._version_suffix(version))


_client: Optional[ShortsClient] = None


def get_client() -> ShortsClient:
    global _client
    if _client is None:
        _client = ShortsClient()
    return _client


def set_client(c: Optional[ShortsClient]) -> None:
    """Tests inject a fake here."""
    global _client
    _client = c

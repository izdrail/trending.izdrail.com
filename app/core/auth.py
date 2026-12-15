"""Single-user session login. Credentials come from the environment, never the repo:
AUTH_USERNAME, AUTH_PASSWORD (both required to enable), optional AUTH_SECRET (cookie signing key) and
AUTH_SESSION_HOURS (default 168 = 7 days), and AUTH_COOKIE_SECURE (set true on HTTPS deployments).
With neither username nor password set, auth is off and a warning is logged.
If only one is set the app is locked (nobody can log in) rather than silently open."""
from __future__ import annotations

import base64
import hashlib
import hmac
import os
import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

COOKIE = "trending_session"
MAX_FAILS, FAIL_WINDOW = 5, 15 * 60
GLOBAL_MAX_FAILS = 30  # X-Forwarded-For can be spoofed, so also cap failures across all addresses
_fails: Dict[str, Deque[float]] = defaultdict(deque)

# open without a session: health check, the login API, and the SPA shell + its static assets (they hold no data)
OPEN_PREFIXES = ("/api/auth/", "/assets/")
OPEN_EXACT = {"/healthz", "/favicon.ico", "/favicon.svg", "/robots.txt"}


def _env(name: str) -> str:
    return os.getenv(name, "")


def username() -> str:
    return _env("AUTH_USERNAME")


def configured() -> bool:
    """Auth is on when either credential is set."""
    return bool(_env("AUTH_USERNAME") or _env("AUTH_PASSWORD"))


def session_seconds() -> int:
    try:
        return max(60, int(float(_env("AUTH_SESSION_HOURS") or 168) * 3600))
    except ValueError:
        return 168 * 3600


def _secret() -> bytes:
    s = _env("AUTH_SECRET") or f"trending-auth|{_env('AUTH_USERNAME')}|{_env('AUTH_PASSWORD')}"
    return hashlib.sha256(s.encode()).digest()  # changing the password (or secret) signs everyone out


def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def make_token(user: str, now: Optional[float] = None) -> str:
    exp = int((now or time.time()) + session_seconds())
    payload = _b64(f"{user}|{exp}".encode())
    sig = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def valid_token(token: Optional[str], now: Optional[float] = None) -> bool:
    if not token or "." not in token or not username() or not _env("AUTH_PASSWORD"):
        return False
    payload, sig = token.rsplit(".", 1)
    good = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, good):
        return False
    try:
        user, exp = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)).decode().rsplit("|", 1)
        return int(exp) > (now or time.time()) and hmac.compare_digest(user, username())
    except Exception:
        return False


def check_credentials(user: str, password: str) -> bool:
    u, p = _env("AUTH_USERNAME"), _env("AUTH_PASSWORD")
    if not u or not p:
        return False
    ok_u = hmac.compare_digest(user.encode(), u.encode())
    ok_p = hmac.compare_digest(password.encode(), p.encode())
    return ok_u and ok_p


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return (fwd.split(",")[0].strip() if fwd else "") or (request.client.host if request.client else "unknown")


def _locked(ip: str, now: float) -> bool:
    q = _fails[ip]
    while q and now - q[0] > FAIL_WINDOW:
        q.popleft()
    g = _fails["*"]
    while g and now - g[0] > FAIL_WINDOW:
        g.popleft()
    return len(q) >= MAX_FAILS or len(g) >= GLOBAL_MAX_FAILS


def _secure(request: Request) -> bool:
    # Production TLS may terminate before this process. Its explicit Secure setting does not
    # depend on any forwarded header. The ASGI scheme already includes any server-trusted proxy info.
    setting = _env("AUTH_COOKIE_SECURE").strip().lower()
    if setting not in ("", "false", "0", "no", "off", "auto"):
        return True  # fail secure even on an invalid production setting
    return request.url.scheme == "https"


def is_authenticated(request: Request) -> bool:
    return (not configured()) or valid_token(request.cookies.get(COOKIE))


class Login(BaseModel):
    username: str
    password: str


router = APIRouter(prefix="/api/auth", tags=["auth"])


@router.post("/login")
def login(body: Login, request: Request):
    if not configured():
        return {"auth_required": False, "authenticated": True}
    ip, now = _client_ip(request), time.time()
    if _locked(ip, now):
        return JSONResponse(status_code=429, content={"error": "Too many failed attempts. Try again in a few minutes."},
                            headers={"Retry-After": str(FAIL_WINDOW)})
    if not check_credentials(body.username, body.password):
        _fails[ip].append(now)
        _fails["*"].append(now)
        return JSONResponse(status_code=401, content={"error": "Invalid username or password"})
    _fails.pop(ip, None)
    resp = JSONResponse({"auth_required": True, "authenticated": True, "username": username()})
    resp.set_cookie(COOKIE, make_token(username()), max_age=session_seconds(), httponly=True, samesite="lax",
                    secure=_secure(request), path="/")
    return resp


@router.post("/logout")
def logout(request: Request):
    resp = JSONResponse({"authenticated": False})
    resp.delete_cookie(COOKIE, path="/", httponly=True, secure=_secure(request), samesite="lax")
    return resp


@router.get("/me")
def me(request: Request):
    return {"auth_required": configured(), "authenticated": is_authenticated(request),
            "username": username() if configured() and is_authenticated(request) else None}


def register(app: FastAPI) -> None:
    from app.core.logging import logger
    if not configured():
        logger.warning("AUTH_USERNAME/AUTH_PASSWORD not set: login is DISABLED and the app is open")
    elif not (_env("AUTH_USERNAME") and _env("AUTH_PASSWORD")):
        logger.error("Only one of AUTH_USERNAME/AUTH_PASSWORD is set: the app is locked until both are set")
    app.include_router(router)

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        path = request.url.path
        private_studio = path == "/api/v2/shorts" or path.startswith("/api/v2/shorts/")
        if (not configured()) or path in OPEN_EXACT or path.startswith(OPEN_PREFIXES) or is_authenticated(request):
            response = await call_next(request)
            if private_studio:
                response.headers["Cache-Control"] = "no-store"
                response.headers["X-Content-Type-Options"] = "nosniff"
            return response
        first = path.lstrip("/").split("/", 1)[0]
        if first in ("api", "static", "openapi.json") or request.method != "GET":
            return JSONResponse(status_code=401, content={"error": "Authentication required"},
                                headers={"Cache-Control": "no-store"} if private_studio else None)
        if first in ("docs", "redoc"):
            return RedirectResponse("/login")
        return await call_next(request)  # SPA shell and client routes carry no data; the SPA shows the login screen

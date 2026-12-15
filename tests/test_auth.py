import time
from http.cookies import SimpleCookie

import pytest
from fastapi.testclient import TestClient

from app.core import auth
from app.factory import create_app


@pytest.fixture()
def secured(monkeypatch):
    monkeypatch.setenv("AUTH_USERNAME", "stefan")
    monkeypatch.setenv("AUTH_PASSWORD", "correct horse")
    auth._fails.clear()
    return TestClient(create_app())


def test_auth_disabled_without_env_keeps_app_open():
    c = TestClient(create_app())
    assert c.get("/api/auth/me").json() == {"auth_required": False, "authenticated": True, "username": None}
    assert c.get("/api/v2/trending").status_code == 200


def test_everything_but_shell_requires_login(secured):
    c = secured
    assert c.get("/healthz").status_code == 200
    assert c.get("/api/auth/me").json()["authenticated"] is False
    for path in ("/api/v2/trending", "/api/v2/news", "/openapi.json", "/api/v1/trends"):
        assert c.get(path).status_code == 401, path
    assert c.post("/api/v2/ai/ask", json={"message": "x"}).status_code == 401
    assert c.get("/docs", follow_redirects=False).status_code in (302, 307)
    assert c.get("/some/spa/route").status_code != 401  # SPA shell has no data


def test_login_logout_flow(secured):
    c = secured
    assert c.post("/api/auth/login", json={"username": "stefan", "password": "nope"}).status_code == 401
    assert c.post("/api/auth/login", json={"username": "x", "password": "correct horse"}).status_code == 401
    r = c.post("/api/auth/login", json={"username": "stefan", "password": "correct horse"})
    assert r.status_code == 200 and r.json()["authenticated"] is True
    sc = r.headers["set-cookie"].lower()
    assert "httponly" in sc and "samesite=lax" in sc and "max-age=" in sc
    assert c.get("/api/v2/trending").status_code == 200
    assert c.get("/api/auth/me").json()["username"] == "stefan"
    c.post("/api/auth/logout")
    assert c.get("/api/v2/trending").status_code == 401


def _session_cookie(response):
    parsed = SimpleCookie()
    parsed.load(response.headers['set-cookie'])
    return parsed[auth.COOKIE]


@pytest.mark.parametrize('raw_proxy', ({}, {'x-forwarded-proto': 'http'}, {'x-forwarded-proto': 'https, http'}))
def test_production_setting_is_secure_even_on_internal_http(secured, monkeypatch, raw_proxy):
    monkeypatch.setenv('AUTH_COOKIE_SECURE', 'true')
    login = secured.post('/api/auth/login', json={'username':'stefan','password':'correct horse'}, headers=raw_proxy)
    assert login.status_code == 200
    for response in (login, secured.post('/api/auth/logout', headers=raw_proxy)):
        cookie = _session_cookie(response)
        assert cookie['secure'] and cookie['httponly'] and cookie['samesite'] == 'lax' and cookie['path'] == '/'


def test_https_login_session_and_logout(secured, monkeypatch):
    monkeypatch.setenv('AUTH_COOKIE_SECURE', 'true')
    client = TestClient(secured.app, base_url='https://testserver')
    r = client.post('/api/auth/login', json={'username':'stefan','password':'correct horse'})
    assert _session_cookie(r)['secure']
    assert client.get('/api/auth/me').json()['authenticated']
    assert _session_cookie(client.post('/api/auth/logout'))['secure']
    assert not client.get('/api/auth/me').json()['authenticated']


def test_local_http_login_and_direct_https_use_asgi_scheme(secured, monkeypatch):
    monkeypatch.setenv('AUTH_COOKIE_SECURE', 'false')
    creds = {'username':'stefan','password':'correct horse'}
    local = secured.post('/api/auth/login', json=creds)
    assert not _session_cookie(local)['secure'] and secured.get('/api/auth/me').json()['authenticated']
    client = TestClient(secured.app, base_url='https://testserver')
    assert _session_cookie(client.post('/api/auth/login', json=creds))['secure']


def test_misspelled_setting_fails_secure(secured, monkeypatch):
    monkeypatch.setenv('AUTH_COOKIE_SECURE','tru')
    r = secured.post('/api/auth/login', json={'username':'stefan','password':'correct horse'})
    assert _session_cookie(r)['secure']


def test_token_tamper_expiry_and_password_change(secured, monkeypatch):
    t = auth.make_token("stefan")
    assert auth.valid_token(t)
    assert not auth.valid_token(t[:-2] + "xx")
    assert not auth.valid_token("garbage")
    assert not auth.valid_token(t, now=time.time() + auth.session_seconds() + 5)
    monkeypatch.setenv("AUTH_PASSWORD", "changed")
    assert not auth.valid_token(t)  # a new password signs everyone out


def test_failed_logins_are_rate_limited(secured):
    for _ in range(auth.MAX_FAILS):
        assert secured.post("/api/auth/login", json={"username": "stefan", "password": "bad"}).status_code == 401
    r = secured.post("/api/auth/login", json={"username": "stefan", "password": "correct horse"})
    assert r.status_code == 429


def test_half_configured_locks_instead_of_opening(monkeypatch):
    monkeypatch.setenv("AUTH_USERNAME", "stefan")
    monkeypatch.delenv("AUTH_PASSWORD", raising=False)
    auth._fails.clear()
    c = TestClient(create_app())
    assert c.get("/api/v2/trending").status_code == 401
    assert c.post("/api/auth/login", json={"username": "stefan", "password": ""}).status_code == 401


def test_spoofed_forwarded_for_cannot_dodge_the_limit(secured):
    for i in range(auth.GLOBAL_MAX_FAILS):
        secured.post("/api/auth/login", json={"username": "stefan", "password": "bad"}, headers={"x-forwarded-for": f"10.0.0.{i}"})
    r = secured.post("/api/auth/login", json={"username": "stefan", "password": "correct horse"}, headers={"x-forwarded-for": "9.9.9.9"})
    assert r.status_code == 429


def test_spa_index_served_no_cache(secured, tmp_path, monkeypatch):
    # The shell must revalidate so a new deploy's hashed bundle reaches open browsers.
    idx = tmp_path / "index.html"
    idx.write_text("<!doctype html><title>t</title>")
    monkeypatch.setattr("app.spa.spa_index", lambda: idx)
    r = secured.get("/some/spa/route")
    assert r.status_code == 200
    assert "no-cache" in r.headers.get("cache-control", "")

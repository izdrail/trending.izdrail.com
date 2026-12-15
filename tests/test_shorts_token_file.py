"""Synthetic server-to-server credential regressions. No network, providers or live files."""
import os

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.redact import redact
from app.factory import create_app
from app.shorts import client, token
from app.shorts.sync import ShortsSync

FAKE = '0f' * 32


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    root = tmp_path / 'data'
    root.mkdir(mode=0o755)
    directory = root / '.shorts-integration'
    directory.mkdir(mode=0o700)
    path = directory / 'token'
    path.write_text(FAKE + '\n')
    path.chmod(0o400)
    monkeypatch.setattr(token, '_DATA_ROOT', root)
    monkeypatch.setenv('SHORTS_API_TOKEN_FILE', token.TOKEN_PATH)
    monkeypatch.setenv('SHORTS_STUDIO_ENABLED', 'true')
    monkeypatch.delenv('SHORTS_API_TOKEN', raising=False)
    token._file_token.cache_clear()
    client.set_client(None)
    yield path
    token._file_token.cache_clear()
    client.set_client(None)


def test_off_does_not_load_valid_mounted_file(token_file, monkeypatch):
    monkeypatch.delenv('SHORTS_STUDIO_ENABLED')
    assert not client.enabled() and not client.ShortsClient().configured()
    assert redact(FAKE) == FAKE  # redaction does not trigger a disabled credential read
    assert token._file_token.cache_info().misses == 0
    assert ShortsSync(lambda: pytest.fail('opened DB with feature off')).tick() == 0


def test_valid_bearer_only_reaches_exact_approved_peer_mock(token_file):
    requests = []

    def peer(req):
        requests.append((req.method, str(req.url), req.headers['Authorization']))
        return httpx.Response(200, json={'protocol_version': 3, 'atomic_creation_receipts': 1,
                                       'versioned_outputs': 1, 'draft_revisions': 1, 'editorial_review': 1})
    assert client.enabled()
    peer_client = client.ShortsClient(transport=httpx.MockTransport(peer))
    peer_client.require_editorial_protocol()
    assert requests == [('GET', 'https://shorts.izdrail.com/api/integrate/capabilities', f'Bearer {FAKE}')]
    assert 'SHORTS_API_TOKEN' not in os.environ
    assert redact(f'bearer {FAKE} / {FAKE}') == 'bearer [redacted] / [redacted]'
    assert token._file_token.cache_info().misses == 1


@pytest.mark.parametrize('scenario', ['absent', 'wrong_root_mode', 'read_denied', 'wrong_dir_mode', 'wrong_file_mode',
                                     'file_link', 'dir_link', 'extra_link', 'dir_instead', 'pipe', 'short', 'long',
                                     'bad_hex', 'extra_newline', 'blank_setting', 'outside_path', 'both'])
def test_invalid_file_state_fails_closed(token_file, monkeypatch, scenario):
    path = token_file
    if scenario == 'absent':
        path.unlink()
    elif scenario == 'wrong_root_mode':
        path.parent.parent.chmod(0o775)
    elif scenario == 'read_denied':
        original = os.open
        def inaccessible(name, *args, **kw):
            if name == 'token':
                raise PermissionError(13, 'synthetic read denied')
            return original(name, *args, **kw)
        monkeypatch.setattr(os, 'open', inaccessible)
    elif scenario == 'wrong_dir_mode':
        path.parent.chmod(0o750)
    elif scenario == 'wrong_file_mode':
        path.chmod(0o440)
    elif scenario == 'file_link':
        target = path.with_name('reference')
        path.rename(target)
        path.symlink_to(target)
    elif scenario == 'dir_link':
        target = path.parent.with_name('destination')
        path.parent.rename(target)
        path.parent.symlink_to(target)
    elif scenario == 'extra_link':
        path.with_name('extra').hardlink_to(path)
    elif scenario == 'dir_instead':
        path.unlink()
        path.mkdir()
    elif scenario == 'pipe':
        path.unlink()
        os.mkfifo(path)
    elif scenario == 'blank_setting':
        monkeypatch.setenv('SHORTS_API_TOKEN_FILE', '')
    elif scenario == 'outside_path':
        monkeypatch.setenv('SHORTS_API_TOKEN_FILE', '/tmp/other-token')
    elif scenario == 'both':
        monkeypatch.setenv('SHORTS_API_TOKEN', 'existing-env-token')
    else:
        path.chmod(0o600)
        path.write_text({'short': '0' * 63, 'long': '0' * 67, 'bad_hex': 'x' * 64,
                         'extra_newline': FAKE + '\n\n'}[scenario])
    assert not client.enabled() and not client.ShortsClient().configured()
    assert ShortsSync(lambda: pytest.fail('opened DB with invalid credential')).tick() == 0


def test_legacy_env_only_mode_works(token_file, monkeypatch):
    monkeypatch.delenv('SHORTS_API_TOKEN_FILE')
    monkeypatch.setenv('SHORTS_API_TOKEN', 'test-legacy-token')
    assert client.enabled() and client.ShortsClient().configured()
    assert token._file_token.cache_info().misses == 0


def test_file_caches_result_until_restart(token_file):
    assert client.enabled() and token.resolve_token(os.environ) == FAKE
    token_file.chmod(0o600)
    token_file.write_text('1a' * 32)
    assert token.resolve_token(os.environ) == FAKE
    token._file_token.cache_clear()  # model the fresh-process boundary
    assert token.resolve_token(os.environ) == '1a' * 32


def test_file_not_served_in_short_routes_static_spa_or_export(token_file, monkeypatch, caplog):
    monkeypatch.setenv('AUTH_USERNAME', 'fixture-user')
    monkeypatch.setenv('AUTH_PASSWORD', 'fixture-password')
    monkeypatch.setenv('AUTH_COOKIE_SECURE', 'true')
    c = TestClient(create_app(), base_url='https://testserver')
    assert c.get('/healthz').status_code == 200
    assert c.get('/api/v2/shorts').status_code == 401
    stamp = c.post('/api/auth/login', json={'username': 'fixture-user', 'password': 'fixture-password'})
    assert stamp.status_code == 200 and '; secure' in stamp.headers['set-cookie'].lower()
    assert c.get('/api/v2/trending').status_code == 200
    assert c.get('/api/v2/shorts').status_code == 200
    assert c.get('/api/v2/shorts/none/video?version=001122334455').status_code == 422
    for route in ('/data/.shorts-integration/token', '/static/.shorts-integration/token',
                  '/api/v1/export/987654321', '/api/v2/shorts'):
        response = c.get(route)
        assert FAKE not in response.text
        if route != '/api/v2/shorts':
            assert response.status_code != 200 or 'text/html' in response.headers.get('content-type', '')
    assert '; secure' in c.post('/api/auth/logout').headers['set-cookie'].lower()
    assert c.get('/api/v2/shorts').status_code == 401
    assert FAKE not in caplog.text


def test_broken_file_preserves_app_launch_and_reports_only_disabled(token_file, monkeypatch, caplog):
    monkeypatch.setenv('AUTH_USERNAME', 'fixture-user')
    monkeypatch.setenv('AUTH_PASSWORD', 'fixture-password')
    monkeypatch.setenv('AUTH_COOKIE_SECURE', 'true')
    token_file.chmod(0o644)
    with TestClient(create_app(), base_url='https://testserver') as c:
        assert c.get('/healthz').status_code == 200
        assert c.post('/api/auth/login', json={'username': 'fixture-user', 'password': 'fixture-password'}).status_code == 200
        assert c.get('/api/v2/trending').status_code == 200
        disabled = c.get('/api/v2/shorts')
        assert disabled.status_code == 503
        assert FAKE not in disabled.text and token.TOKEN_PATH not in disabled.text
    assert FAKE not in caplog.text and token.TOKEN_PATH not in caplog.text

import asyncio

import httpx
import pytest

from app.core.redact import redact
from app.providers.http import HttpClient, HttpError

SENTINEL = "EAAB-SENTINEL-TOKEN-1234567890"


async def _ns(_):
    return None


def test_redact_params_bearer_and_env(monkeypatch):
    monkeypatch.setenv("IG_ACCESS_TOKEN", SENTINEL)
    out = redact(f"GET https://graph.facebook.com/x?q=a&access_token={SENTINEL}&fields=id Authorization: Bearer {SENTINEL} raw {SENTINEL}")
    assert SENTINEL not in out and "q=a" in out and "fields=id" in out


def test_http_error_and_log_never_contain_token_in_url(caplog):
    c = HttpClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)), sleep=_ns, retries=1)
    url = f"https://graph.facebook.com/v25.0/ig_hashtag_search?access_token={SENTINEL}&q=x"
    with caplog.at_level("WARNING"):
        with pytest.raises(HttpError) as e:
            asyncio.run(c.get(url))
    assert SENTINEL not in str(e.value) and SENTINEL not in caplog.text


def test_run_error_is_redacted(db, monkeypatch):
    from app.jobs.scheduler import Scheduler
    from app.db.models import ProviderRun
    from app.providers.base import Provider
    from app.providers.registry import register, _REGISTRY

    class Leaky(Provider):
        name = "leaky_test"
        display_name = "x"

        async def collect(self, ctx):
            raise RuntimeError(f"boom https://x/?access_token={SENTINEL}")
    register(Leaky)
    try:
        s = Scheduler(session_factory=__import__("app.db.session", fromlist=["SessionLocal"]).SessionLocal)
        run = asyncio.run(s.run_provider("leaky_test"))
        assert run.status == "failed" and SENTINEL not in run.error and "[redacted]" in run.error
    finally:
        _REGISTRY.pop("leaky_test", None)

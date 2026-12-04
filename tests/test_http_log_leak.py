import asyncio
import logging

import httpx

from app.core.logging import quiet_http_loggers
from app.providers.http import HttpClient


def test_real_http_client_does_not_log_query_secret(caplog):
    logging.getLogger("httpx").setLevel(logging.NOTSET)
    quiet_http_loggers()
    caplog.set_level(logging.INFO)

    async def ns(_):
        return None
    c = HttpClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})), sleep=ns)
    asyncio.run(c.get("https://example.com/x", params={"key": "SECRET-KEY-123"}))
    assert "SECRET-KEY-123" not in caplog.text

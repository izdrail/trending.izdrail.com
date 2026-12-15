"""Scrub secrets from anything that is logged or stored (run errors, log lines). Tokens must travel in headers or
params; this is the safety net for when one ends up in a URL or an exception message anyway."""
from __future__ import annotations

import os
import re

from app.shorts.token import loaded_file_token

_PARAM = re.compile(r"(?i)((?:access_token|token|client_secret|api_key|apikey|key|secret|password|code)=)[^&\s\"']+")
_BEARER = re.compile(r"(?i)\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}")
SECRET_ENV = ("IG_ACCESS_TOKEN", "REDDIT_CLIENT_SECRET", "REDDIT_CLIENT_ID", "YOUTUBE_API_KEY", "ADMIN_API_KEY",
              "AUTH_PASSWORD", "AUTH_SECRET", "GOOGLE_CLIENT_SECRET", "GOOGLE_REFRESH_TOKEN",
              "BING_WEBMASTER_API_KEY", "YANDEX_WEBMASTER_TOKEN", "CLOUDFLARE_ANALYTICS_TOKEN", "SHORTS_API_TOKEN")


def redact(text) -> str:
    s = str(text)
    for name in SECRET_ENV:
        v = os.environ.get(name)
        if v and len(v) >= 6:
            s = s.replace(v, "[redacted]")
    if file_token := loaded_file_token():
        s = s.replace(file_token, "[redacted]")
    s = _PARAM.sub(r"\1[redacted]", s)
    return _BEARER.sub(r"\1 [redacted]", s)

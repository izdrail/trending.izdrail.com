"""Project-only source metadata. This module validates text and URLs; it never fetches them."""
from __future__ import annotations

import hashlib
import ipaddress
import json
import re
from unicodedata import category
from urllib.parse import urlsplit

SUMMARY_LIMIT = 1200
URL_LIMIT = 1000
SUMMARY_ERROR = "Add a short, plain-text summary from the publisher's article (no links or markup)."
URL_ERROR = "Add the original publisher's HTTPS article URL, not an aggregator link."
REVIEW_REQUIRED = "Review the source for this story and add its missing summary or original publisher URL."
LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.I | re.ASCII)


def summary_text(value: str) -> str:
    if len(value) > SUMMARY_LIMIT or any(category(ch).startswith("C") and ch not in "\n\r\t" for ch in value):
        raise ValueError(SUMMARY_ERROR)
    text = " ".join(value.split())
    if not text or "<" in text or ">" in text or re.search(r"(?:https?://|www\.)", text, re.I):
        raise ValueError(SUMMARY_ERROR)
    return text


def publisher_url(value: str) -> str:
    text = value.strip()
    if len(text) > URL_LIMIT or not text.startswith("https://") or any(
        ch.isspace() or category(ch).startswith("C") or ch in "\\<>\"'" for ch in text
    ):
        raise ValueError(URL_ERROR)
    try:
        parts = urlsplit(text)
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        raise ValueError(URL_ERROR) from None
    if (parts.username is not None or parts.password is not None or port not in (None, 443)
            or not parts.path.strip("/") or parts.fragment or text.endswith("#")):
        raise ValueError(URL_ERROR)
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        raise ValueError(URL_ERROR)
    labels = host.split(".")
    if (len(labels) < 2 or len(host) > 253 or not all(LABEL.fullmatch(label) for label in labels)
            or labels[-1].isdigit() or labels[-1] in {"local", "localhost", "internal", "onion"}
            or host in {"news.google.com", "consent.google.com"}
            or host.endswith((".news.google.com", ".consent.google.com"))):
        raise ValueError(URL_ERROR)
    # Only the user can confirm that a syntactically valid link points to this publisher and story.
    return text


def review_needed(summary: str | None, url: str) -> dict[str, bool]:
    result = {"summary": False, "publisher_url": False}
    for field, validator, value in (("summary", summary_text, summary or ""), ("publisher_url", publisher_url, url)):
        try:
            validator(value)
        except ValueError:
            result[field] = True
    return result


def story_revision(article) -> str:
    """Digest of the exact stored metadata returned for review and used in project creation."""
    fields = [article.id, article.title, article.summary, article.url, article.source, article.provider,
              article.published_at.isoformat() if article.published_at else None]
    return hashlib.sha256(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def publisher_host(url: str) -> str:
    return (urlsplit(publisher_url(url)).hostname or "").removeprefix("www.")

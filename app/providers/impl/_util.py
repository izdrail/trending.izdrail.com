"""Small helpers shared by community providers (lane C). Pure functions, no I/O."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Dict, List, Optional

ATOM = "{http://www.w3.org/2005/Atom}"


def utcnow_hour() -> datetime:
    """Naive UTC datetime floored to the hour (stable dedupe key for point-in-time ranks)."""
    return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)


def from_epoch(ts: Optional[float]) -> Optional[datetime]:
    if ts is None:
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).replace(tzinfo=None)


def parse_iso(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        d = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo:
        d = d.astimezone(timezone.utc).replace(tzinfo=None)
    return d


def parse_atom(xml_text: str) -> List[Dict[str, Optional[str]]]:
    """Return [{title, link, published, author, id}] for an Atom feed."""
    root = ET.fromstring(xml_text)
    out = []
    for e in root.findall(f"{ATOM}entry"):
        link = None
        for l in e.findall(f"{ATOM}link"):
            if l.get("rel", "alternate") == "alternate":
                link = l.get("href")
                break
        author = e.find(f"{ATOM}author/{ATOM}name")
        out.append({
            "title": (e.findtext(f"{ATOM}title") or "").strip(),
            "link": link,
            "published": e.findtext(f"{ATOM}published") or e.findtext(f"{ATOM}updated"),
            "author": author.text.strip() if author is not None and author.text else None,
            "id": e.findtext(f"{ATOM}id"),
        })
    return out


_TAG = re.compile(r"<[^>]+>")


def strip_html(s: Optional[str]) -> str:
    return re.sub(r"\s+", " ", _TAG.sub(" ", s or "")).strip()

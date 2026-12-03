"""Google News helpers shared by the provider and the news service (lane B): URL decode, title cleanup,
RSS parsing, token-based clustering. Pure functions, no I/O."""
from __future__ import annotations

import base64
import html
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

_ENC_PREFIX = "https://news.google.com/rss/articles/"
_ENC_CONSENT = "https://consent.google.com/m?continue=https://news.google.com/rss/articles/"
_ENC_RE = re.compile(r"^(?:%s|%s)(?P<tok>[^?]+)" % (re.escape(_ENC_CONSENT), re.escape(_ENC_PREFIX)))
_DEC_RE = re.compile(rb'^\x08\x13".+?(?P<url>http[^\xd2]+)\xd2\x01', re.S)
_TAG = re.compile(r"<[^>]+>")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "at", "by", "with", "is", "are", "as",
         "after", "over", "from", "new", "says", "say", "its", "his", "her", "has", "have"}


def decode_google_news_url(url: str) -> str:
    """Old-style Google News tokens embed the publisher URL in base64. Newer opaque tokens cannot be decoded
    offline, so the original news.google.com link (which redirects to the publisher) is returned unchanged."""
    m = _ENC_RE.match(url or "")
    if not m:
        return url
    try:
        tok = m.group("tok")
        raw = base64.urlsafe_b64decode(tok + "=" * (-len(tok) % 4))
        d = _DEC_RE.match(raw)
        return d.group("url").decode() if d else url
    except Exception:
        return url


def split_title_publisher(title: str, publisher: Optional[str]) -> Tuple[str, Optional[str]]:
    """Google News titles end with ' - Publisher'. Strip it, and use it when no <source> was given."""
    title = html.unescape((title or "").strip())
    if publisher and title.endswith(" - " + publisher):
        return title[: -len(publisher) - 3].strip(), publisher
    if " - " in title:
        head, tail = title.rsplit(" - ", 1)
        if not publisher and 0 < len(tail) <= 60:
            return head.strip(), tail.strip()
    return title, publisher


def tokens(title: str) -> frozenset:
    return frozenset(w for w in (x.lower() for x in _WORD.findall(title or "")) if len(w) > 2 and w not in _STOP)


def similar(a: frozenset, b: frozenset, threshold: float = 0.6) -> bool:
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= threshold


def cluster_titles(titles: List[str], threshold: float = 0.6) -> List[int]:
    """Union-find over token Jaccard similarity. Returns a cluster index per title (stable, first-seen order)."""
    toks = [tokens(t) for t in titles]
    parent = list(range(len(titles)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Jaccard > 0 needs a shared token, so only compare against earlier titles that share one (same result, far fewer pairs).
    by_token: Dict[str, List[int]] = {}
    for i in range(len(titles)):
        cands = sorted({j for t in toks[i] for j in by_token.get(t, ())}) if threshold > 0 else range(i)
        for j in cands:
            if similar(toks[i], toks[j], threshold):
                parent[find(i)] = find(j)
        for t in toks[i]:
            by_token.setdefault(t, []).append(i)
    roots: Dict[int, int] = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(titles))]


def parse_rfc822(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        d = parsedate_to_datetime(value.strip())
    except Exception:
        return None
    if d.tzinfo:
        d = d.astimezone(timezone.utc).replace(tzinfo=None)
    return d


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _child_text(el: ET.Element, name: str) -> Optional[str]:
    for c in el:
        if _local(c.tag) == name:
            return (c.text or "").strip() or None
    return None


def _children(el: ET.Element, name: str) -> List[ET.Element]:
    return [c for c in el if _local(c.tag) == name]


_LI = re.compile(r'<li>\s*<a[^>]*href="(?P<u>[^"]+)"[^>]*>(?P<t>.*?)</a>(?:&nbsp;|\s)*(?:<font[^>]*>(?P<p>.*?)</font>)?', re.S)


def parse_news_rss(xml_text: str, max_items: int = 100) -> List[dict]:
    """Parse a Google News RSS feed. Each item: title, url, source, published_at, related[] (other publications
    covering the same story, from the item's description list). Titles/links/publishers only, no bodies."""
    root = ET.fromstring(xml_text)
    out = []
    for item in root.iter("item"):
        raw_title = _child_text(item, "title")
        link = _child_text(item, "link")
        if not raw_title or not link:
            continue
        src_el = next(iter(_children(item, "source")), None)
        publisher = (src_el.text or "").strip() if src_el is not None and src_el.text else None
        title, publisher = split_title_publisher(raw_title, publisher)
        related = []
        desc = _child_text(item, "description") or ""
        for m in _LI.finditer(html.unescape(desc)):
            rt = html.unescape(_TAG.sub("", m.group("t"))).strip()
            rp = html.unescape(_TAG.sub("", m.group("p") or "")).strip() or None
            rt, rp = split_title_publisher(rt, rp)
            if rt and m.group("u") != link and not (rt == title and rp == publisher):
                related.append({"title": rt, "url": m.group("u"), "source": rp})
        out.append({"title": title, "url": link, "source": publisher,
                    "published_at": parse_rfc822(_child_text(item, "pubDate")), "related": related})
        if len(out) >= max_items:
            break
    return out


def parse_trends_rss(xml_text: str) -> List[dict]:
    """Parse the Google Trends daily-trending RSS (ht: namespace, matched by local name)."""
    root = ET.fromstring(xml_text)
    out = []
    for rank, item in enumerate(root.iter("item"), start=1):
        title = _child_text(item, "title")
        if not title:
            continue
        news = []
        for n in _children(item, "news_item"):
            news.append({"title": _child_text(n, "news_item_title"), "url": _child_text(n, "news_item_url"),
                         "source": _child_text(n, "news_item_source"), "snippet": _child_text(n, "news_item_snippet")})
        out.append({"keyword": html.unescape(title), "rank": rank, "traffic_raw": _child_text(item, "approx_traffic"),
                    "traffic": parse_traffic(_child_text(item, "approx_traffic")),
                    "published_at": parse_rfc822(_child_text(item, "pubDate")),
                    "link": _child_text(item, "link"), "news": [n for n in news if n["url"] and n["title"]]})
    return out


def parse_traffic(raw: Optional[str]) -> Optional[float]:
    """'200K+' -> 200000, '2M+' -> 2000000, '500+' -> 500. This is a lower-bound bucket, so it is an estimate."""
    if not raw:
        return None
    m = re.match(r"^\s*([\d,.]+)\s*([KkMmBb]?)", raw)
    if not m:
        return None
    try:
        n = float(m.group(1).replace(",", ""))
    except ValueError:
        return None
    return n * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[m.group(2).lower()]

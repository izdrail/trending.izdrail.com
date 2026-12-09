"""IndexNow ported from trafic services/indexnow.ts: tell participating search engines (Bing, Yandex,
Seznam, Naver...) that URLs changed. Each site gets its own generated key and a downloadable key
file; submission is blocked until the key file is verified live (or forced). Trending has no demo
sites, so the demo-site guard is dropped. Keys live only in tr_indexnow_keys; this module never
touches key files on disk or any Cloudflare Worker files.
"""
from __future__ import annotations

import json
import re
import secrets
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy import text
from sqlalchemy.orm import Session

INDEXNOW_ENDPOINTS = [
    "https://api.indexnow.org/indexnow",
    "https://www.bing.com/indexnow",
    "https://yandex.com/indexnow",
    "https://search.seznam.cz/indexnow",
    "https://searchadvisor.naver.com/indexnow",
]
DEFAULT_ENDPOINT = INDEXNOW_ENDPOINTS[0]
MAX_URLS_PER_SUBMISSION = 10_000
KEY_RE = re.compile(r"^[A-Za-z0-9-]{8,128}$")


class IndexNowError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def is_valid_key(key: str) -> bool:
    return bool(KEY_RE.match(key))


def generate_key() -> str:
    return secrets.token_hex(16)


def _site_domain(db: Session, website_id: int) -> str:
    row = db.execute(text("SELECT domain FROM tr_websites WHERE id = :wid"), {"wid": website_id}).mappings().first()
    if not row:
        raise IndexNowError(404, "website not found")
    return row["domain"].lower()


def get_or_create_key(db: Session, website_id: int) -> Dict[str, Any]:
    _site_domain(db, website_id)
    existing = db.execute(text("SELECT * FROM tr_indexnow_keys WHERE website_id = :wid"), {"wid": website_id}).mappings().first()
    if existing:
        return dict(existing)
    db.execute(text("INSERT INTO tr_indexnow_keys (website_id, key, created_at) VALUES (:wid, :key, :now)"),
               {"wid": website_id, "key": generate_key(), "now": datetime.now(timezone.utc)})
    db.commit()
    return dict(db.execute(text("SELECT * FROM tr_indexnow_keys WHERE website_id = :wid"), {"wid": website_id}).mappings().one())


def rotate_key(db: Session, website_id: int, key: Optional[str] = None) -> Dict[str, Any]:
    """Replace the key (the old file on the site stops being valid). Resets verification."""
    _site_domain(db, website_id)
    nxt = key or generate_key()
    if not is_valid_key(nxt):
        raise IndexNowError(400, "key must be 8-128 characters: letters, digits, dash")
    get_or_create_key(db, website_id)
    db.execute(text("UPDATE tr_indexnow_keys SET key = :key, verified_at = NULL, checked_at = NULL, check_detail = NULL "
                    "WHERE website_id = :wid"), {"key": nxt, "wid": website_id})
    db.commit()
    return dict(db.execute(text("SELECT * FROM tr_indexnow_keys WHERE website_id = :wid"), {"wid": website_id}).mappings().one())


def key_file_name(key: str) -> str:
    return f"{key}.txt"


def key_file_url(domain: str, key: str) -> str:
    return f"https://{domain}/{key_file_name(key)}"


def _fetch(url: str, timeout: int, user_agent: str) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"user-agent": user_agent})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, res.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace") if e.fp else ""


def verify_key_file(db: Session, website_id: int) -> Dict[str, Any]:
    """Fetch https://<domain>/<key>.txt and compare. Updates verification state."""
    domain = _site_domain(db, website_id)
    k = get_or_create_key(db, website_id)
    url = key_file_url(domain, k["key"])
    ok = False
    try:
        status, body = _fetch(url, 15, "TraficIndexNowCheck/1.0")
        body = body.strip()
        if not 200 <= status < 300:
            detail = f"key file returned HTTP {status}"
        elif body != k["key"]:
            detail = "key file is reachable but its content does not equal the key"
        else:
            ok, detail = True, "key file verified"
    except Exception as e:
        detail = f"could not fetch key file: {e}"
    now = datetime.now(timezone.utc)
    db.execute(text("UPDATE tr_indexnow_keys SET checked_at = :now, check_detail = :detail, "
                    "verified_at = :ver WHERE website_id = :wid"),
               {"now": now, "detail": detail, "ver": now if ok else None, "wid": website_id})
    db.commit()
    return {"ok": ok, "detail": detail, "url": url}


def clean_urls(domain: str, input_: Any) -> Dict[str, Any]:
    """Keep only absolute http(s) URLs on the site's own host (domain or www.domain), de-duplicated."""
    if isinstance(input_, list):
        raw = input_
    elif isinstance(input_, str):
        raw = re.split(r"\r?\n", input_)
    else:
        raw = []
    seen, urls, rejected = set(), [], []
    allowed = {domain, f"www.{domain}"}
    for r in raw:
        s = str(r or "").strip()
        if not s:
            continue
        try:
            u = urlsplit(s)
        except ValueError:
            rejected.append({"url": s, "reason": "not an absolute URL"})
            continue
        if u.scheme not in ("http", "https"):
            rejected.append({"url": s, "reason": "only http(s) URLs"})
            continue
        if (u.hostname or "").lower() not in allowed:
            rejected.append({"url": s, "reason": f"host must be {domain}"})
            continue
        norm = urlunsplit((u.scheme, u.netloc, u.path, u.query, ""))
        if norm in seen:
            continue
        seen.add(norm)
        urls.append(norm)
    return {"urls": urls, "rejected": rejected}


STATUS_TEXT = {200: "accepted", 202: "accepted, key validation pending", 400: "bad request",
               403: "key not valid (is the key file live?)", 422: "URLs do not match the host or key",
               429: "too many requests, try later"}


def submit_urls(db: Session, website_id: int, input_: Any, endpoint: Optional[str] = None,
                trigger: str = "manual", force: bool = False) -> Dict[str, Any]:
    domain = _site_domain(db, website_id)
    endpoint = endpoint or DEFAULT_ENDPOINT
    if endpoint not in INDEXNOW_ENDPOINTS:
        raise IndexNowError(400, "unsupported IndexNow endpoint")
    k = get_or_create_key(db, website_id)
    if not k["verified_at"] and not force:
        raise IndexNowError(409, "key file not verified yet: publish it on the site and run Verify, or force the submission")
    cleaned = clean_urls(domain, input_)
    urls, rejected = cleaned["urls"], cleaned["rejected"]
    if not urls:
        raise IndexNowError(400, f"no valid URLs ({rejected[0]['reason']})" if rejected else "no URLs given")
    if len(urls) > MAX_URLS_PER_SUBMISSION:
        raise IndexNowError(400, f"max {MAX_URLS_PER_SUBMISSION} URLs per submission")

    status = 0
    try:
        payload = json.dumps({"host": domain, "key": k["key"], "keyLocation": key_file_url(domain, k["key"]),
                              "urlList": urls}).encode()
        req = urllib.request.Request(endpoint, data=payload, method="POST",
                                     headers={"content-type": "application/json; charset=utf-8"})
        try:
            with urllib.request.urlopen(req, timeout=30) as res:
                status = res.status
        except urllib.error.HTTPError as e:
            status = e.code
        detail = STATUS_TEXT.get(status, f"HTTP {status}")
    except Exception as e:
        detail = f"network error: {e}"
    ok = status in (200, 202)
    r = db.execute(text("""INSERT INTO tr_indexnow_submissions (website_id, endpoint, trigger, url_count, status_code, ok, detail, sample_json, created_at)
        VALUES (:wid, :ep, :trig, :n, :sc, :ok, :detail, :sample, :now)"""),
        {"wid": website_id, "ep": endpoint, "trig": trigger, "n": len(urls), "sc": status or None,
         "ok": 1 if ok else 0, "detail": detail, "sample": json.dumps(urls[:20]), "now": datetime.now(timezone.utc)})
    db.commit()
    return {"ok": ok, "status": status, "submitted": len(urls), "rejected": rejected, "endpoint": endpoint,
            "detail": detail, "submissionId": r.lastrowid}


def _child_sitemap_allowed(url: str, domain: str) -> bool:
    """Child sitemaps must stay on the site's own host over https (SSRF guard)."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    if parts.scheme.lower() != "https":
        return False
    host = (parts.hostname or "").lower().rstrip(".")
    d = domain.lower().rstrip(".")
    apex = d[4:] if d.startswith("www.") else d
    return host in {apex, f"www.{apex}"}


def sitemap_urls(domain: str, limit: int = MAX_URLS_PER_SUBMISSION) -> List[str]:
    """Collect <loc> URLs from a sitemap (one level of sitemap index, capped)."""
    def locs(xml: str) -> List[str]:
        return [m.group(1).replace("&amp;", "&") for m in re.finditer(r"<loc>\s*([^<\s]+)\s*</loc>", xml, re.I)]

    def fetch_text(u: str) -> str:
        status, body = _fetch(u, 20, "TraficIndexNow/1.0")
        if not 200 <= status < 300:
            raise IndexNowError(502, f"sitemap {u} returned HTTP {status}")
        return body

    out: List[str] = []
    root = fetch_text(f"https://{domain}/sitemap.xml")
    if re.search(r"<sitemapindex", root, re.I):
        for child in locs(root)[:10]:
            if not _child_sitemap_allowed(child, domain):
                continue  # off-host or non-https child sitemap: never fetch
            try:
                out.extend(locs(fetch_text(child)))
            except Exception:
                pass  # skip broken child sitemap
            if len(out) >= limit:
                break
    else:
        out.extend(locs(root))
    return out[:limit]


def list_sites(db: Session) -> List[Dict[str, Any]]:
    sites = db.execute(text("SELECT id, domain FROM tr_websites WHERE active = 1 ORDER BY domain")).mappings().all()
    out = []
    for s in sites:
        k = db.execute(text("SELECT * FROM tr_indexnow_keys WHERE website_id = :wid"), {"wid": s["id"]}).mappings().first()
        last = db.execute(text("""SELECT created_at, ok, url_count, detail FROM tr_indexnow_submissions
            WHERE website_id = :wid ORDER BY id DESC LIMIT 1"""), {"wid": s["id"]}).mappings().first()
        out.append({
            "websiteId": s["id"], "domain": s["domain"], "key": k["key"] if k else None,
            "verifiedAt": k["verified_at"] if k else None, "checkedAt": k["checked_at"] if k else None,
            "checkDetail": k["check_detail"] if k else None,
            "keyFileUrl": key_file_url(s["domain"], k["key"]) if k else None,
            "lastSubmission": {"createdAt": last["created_at"], "ok": bool(last["ok"]),
                               "urlCount": last["url_count"], "detail": last["detail"]} if last else None})
    return out


def list_submissions(db: Session, limit: int = 50, website_id: Optional[int] = None) -> List[Dict[str, Any]]:
    where = "WHERE s.website_id = :wid" if website_id else ""
    params = {"wid": website_id, "lim": limit} if website_id else {"lim": limit}
    return [dict(r) for r in db.execute(text(f"""SELECT s.id, s.website_id, w.domain, s.endpoint, s.trigger, s.url_count,
        s.status_code, s.ok, s.detail, s.sample_json, s.created_at
        FROM tr_indexnow_submissions s JOIN tr_websites w ON w.id = s.website_id {where}
        ORDER BY s.id DESC LIMIT :lim"""), params).mappings().all()]

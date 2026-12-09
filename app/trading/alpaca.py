"""Alpaca client. All trading calls go to the paper API only (guards.paper_url builds every URL);
market data and news use the data host. The single write call is submit_paper_order(): one small
manual order per click on the paper-trade button. There is no cancel/close call and no scheduled
or automatic order path anywhere in the app."""
from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, Optional, Tuple

import httpx

from app.trading import guards

TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
EQUITY_RANGES = {"1D": "period=1D&timeframe=15Min", "1W": "period=1W&timeframe=1H", "1M": "period=1M&timeframe=1D",
                 "1Y": "period=1A&timeframe=1D", "5Y": "period=5A&timeframe=1D"}
BAR_RANGES = {"1D": (7, "15Min"), "1W": (7, "1Hour"), "1M": (31, "1Day"), "1Y": (366, "1Day"), "5Y": (5 * 366, "1Week")}

_cache: Dict[str, Tuple[float, Any]] = {}


class AlpacaError(Exception):
    pass


class NotConfigured(AlpacaError):
    pass


class DuplicateOrder(AlpacaError):
    """Same symbol re-submitted inside the double-click window."""


def configured() -> bool:
    return bool(os.getenv("ALPACA_API_KEY") and os.getenv("ALPACA_SECRET_KEY"))


def _headers() -> dict:
    if not configured():
        raise NotConfigured("Alpaca paper keys are not configured")
    return {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}


def _send(url: str, params: Optional[dict], headers: dict) -> httpx.Response:
    with httpx.Client(timeout=10) as c:
        return c.get(url, params=params, headers=headers)


def _get(url: str, params: Optional[dict] = None) -> Any:
    headers = _headers()
    try:
        r = _send(url, params, headers)
    except httpx.HTTPError as e:
        raise AlpacaError("Alpaca request failed") from e
    if r.status_code >= 400:
        raise AlpacaError(f"Alpaca request failed ({r.status_code}): {_error_message(r)}")
    return r.json()


def _error_message(r: httpx.Response) -> str:
    """Alpaca's own short error text ({"message": ...}), capped; never headers or request data."""
    try:
        msg = r.json().get("message")
    except Exception:
        msg = None
    return str(msg)[:200] if msg else "no detail"


def _cached(key: str, ttl: float, fn: Callable[[], Any]) -> Any:
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = fn()
    _cache[key] = (time.time(), val)
    return val


def valid_ticker(symbol: str) -> str:
    s = (symbol or "").upper()
    if not TICKER_RE.match(s):
        raise ValueError("Invalid ticker")
    return s


def paper_read(path: str, params: Optional[dict] = None) -> Any:
    """GET on the paper trading API only (guards.paper_url refuses anything else)."""
    return _get(guards.paper_url(path), params)


def account() -> dict:
    return paper_read("account")


def positions() -> list:
    return paper_read("positions")


def orders(limit: int = 25) -> list:
    return paper_read("orders", {"status": "all", "limit": min(max(limit, 1), 100), "direction": "desc"})


def asset(symbol: str) -> Optional[dict]:
    """GET paper /v2/assets/{symbol}: the asset dict, or None when Alpaca does not carry it (404)."""
    symbol = valid_ticker(symbol)
    try:
        return paper_read(f"assets/{symbol}")
    except AlpacaError as e:
        if "(404)" in str(e):
            return None
        raise


ASSET_TTL = 6 * 3600  # assets rarely change; cache the tradability check per symbol


def tradable(symbol: str) -> Optional[bool]:
    """True: tradable on Alpaca. False: not found or not tradable. None: unknown (no keys / broker error)."""
    symbol = valid_ticker(symbol)
    hit = _cache.get(f"asset:{symbol}")
    if hit and time.time() - hit[0] < ASSET_TTL:
        return hit[1]
    try:
        a = asset(symbol)
    except AlpacaError:
        return None  # broker unreachable or keys missing: unknown, do not block
    result = bool(a and a.get("tradable"))
    _cache[f"asset:{symbol}"] = (time.time(), result)
    return result


MAX_PAPER_QTY = 10          # the button trades small; sizing is not the point of paper
MAX_PAPER_NOTIONAL = 1000.0  # USD cap per click, checked against the latest daily close
DOUBLE_CLICK_WINDOW = 10.0   # seconds: reject a second order for the same symbol inside this window

_last_submit: Dict[str, float] = {}  # symbol -> epoch; the in-process double-click guard


def _post(url: str, payload: dict) -> Any:
    headers = _headers()
    try:
        with httpx.Client(timeout=10) as c:
            r = c.post(url, json=payload, headers=headers)
    except httpx.HTTPError as e:
        raise AlpacaError("Alpaca request failed") from e
    if r.status_code >= 400:
        raise AlpacaError(f"Alpaca request failed ({r.status_code}): {_error_message(r)}")
    return r.json()


def paper_post(path: str, payload: dict) -> Any:
    """POST on the paper trading API only (guards.paper_url refuses anything else)."""
    return _post(guards.paper_url(path), payload)


def submit_paper_order(symbol: str, qty: int, client_order_id: Optional[str] = None) -> dict:
    """One manual market BUY on the PAPER account, triggered by the paper-trade button only.
    Caps: qty 1..MAX_PAPER_QTY and qty * latest daily close <= MAX_PAPER_NOTIONAL.
    Guards against double submission: Alpaca dedupes client_order_id, and a second click for the
    same symbol inside DOUBLE_CLICK_WINDOW is refused before anything reaches the broker."""
    from app.core.logging import logger
    symbol = valid_ticker(symbol)
    if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1 or qty > MAX_PAPER_QTY:
        raise ValueError(f"qty must be a whole number 1..{MAX_PAPER_QTY}")
    now = time.time()
    if now - _last_submit.get(symbol, 0.0) < DOUBLE_CLICK_WINDOW:
        raise DuplicateOrder(f"an order for {symbol} was placed seconds ago; wait and check the orders list")
    if tradable(symbol) is False:
        raise ValueError(f"{symbol} is not tradable on Alpaca (unknown or suspended asset)")
    b = bars(symbol, "1M").get("bars") or []
    if not b:
        raise AlpacaError("No recent price data; refusing to size the order")
    last_close = float(b[-1]["c"])
    if last_close * qty > MAX_PAPER_NOTIONAL:
        raise ValueError(f"order value ${last_close * qty:,.0f} exceeds the ${MAX_PAPER_NOTIONAL:,.0f} paper cap")
    payload = {"symbol": symbol, "qty": str(qty), "side": "buy", "type": "market", "time_in_force": "day"}
    if client_order_id:
        payload["client_order_id"] = str(client_order_id)[:48]  # Alpaca dedupes on this (max 48 chars)
    _last_submit[symbol] = now
    result = paper_post("orders", payload)
    logger.info("trading: paper order placed symbol=%s qty=%s order_id=%s client_order_id=%s",
                symbol, qty, result.get("id"), client_order_id or "-")
    return result


def reset_submit_guard_for_tests() -> None:
    _last_submit.clear()


def equity_history(rng: str = "1M") -> dict:
    q = EQUITY_RANGES.get(rng)
    if not q:
        raise ValueError("Unsupported range")
    return paper_read("account/portfolio/history?" + q)


def bars(symbol: str, rng: str = "1Y") -> dict:
    symbol = valid_ticker(symbol)
    if rng not in BAR_RANGES:
        raise ValueError("Unsupported range")
    days, tf = BAR_RANGES[rng]

    def load():
        end = datetime.now(timezone.utc) - timedelta(minutes=20)  # IEX feed delay
        start = end - timedelta(days=days)
        d = _get(f"{guards.DATA_URL}/v2/stocks/{symbol}/bars",
                 {"timeframe": tf, "start": start.isoformat(), "end": end.isoformat(), "limit": 10000,
                  "adjustment": "split", "feed": "iex", "sort": "asc"})
        b = d.get("bars") or []
        if rng == "1D" and b:
            day = b[-1]["t"][:10]
            b = [x for x in b if x["t"].startswith(day)]
        return {"symbol": symbol, "range": rng, "bars": b, "feed": "Alpaca IEX", "interval": tf,
                "asOf": datetime.now(timezone.utc).isoformat()}
    return _cached(f"bars:{symbol}:{rng}", 300, load)


_STOP = {"incorporated", "corporation", "company", "limited", "group", "holdings", "corp", "stock", "trust", "fund",
         "shares", "common", "class"}


def _relevant(headline: str, symbol: str, company: str) -> bool:
    if not company:
        return True
    title = headline.lower()
    tokens = [t for t in re.sub(r"[^a-z0-9 ]", " ", company.lower()).split() if len(t) > 3 and t not in _STOP]
    return any(t in title for t in tokens) or bool(re.search(r"\b" + re.escape(symbol) + r"\b", headline, re.I))


def news(symbol: str, company: str = "") -> dict:
    symbol = valid_ticker(symbol)

    def load():
        d = _get(f"{guards.DATA_URL}/v1beta1/news", {"symbols": symbol, "limit": 6, "sort": "desc", "exclude_contentless": "false"})
        items = []
        for n in d.get("news") or []:
            h = str(n.get("headline") or "")
            if not _relevant(h, symbol, company):
                continue
            url = n.get("url") or ""
            items.append({"title": h[:400], "source": str(n.get("source") or "Unknown source"),
                          "url": url if url.startswith("https://") else None, "publishedAt": n.get("created_at"),
                          "symbols": n.get("symbols") or []})
        return {"symbol": symbol, "provider": "Alpaca news feed", "asOf": datetime.now(timezone.utc).isoformat(), "items": items}
    return _cached(f"news:{symbol}:{company}", 600, load)

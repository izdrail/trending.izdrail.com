"""financialdata.net (fdnpy) enrichment provider. READ-ONLY context for the trading panel: fundamentals, earnings
calendar, insider and institutional activity. Alpaca stays the source of truth for quotes and orders; nothing in
this module is imported by the order, guard, signal, recommendation or AI-desk code (a test enforces it).
Tiers (financialdata.net/pricing): standard = key metrics + company info; premium adds event calendars, insider and
institutional trading. FDN_TIER says which one the key is on; a feature above the tier answers "premium_required"
without calling the API. The key travels as the documented ?key= query param, so errors never echo URLs or params."""
from __future__ import annotations

import os
import re
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import httpx

BASE = "https://financialdata.net/api/v1/"
TICKER_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
TIERS = ("standard", "premium")
FEATURES = {"fundamentals": "standard", "earnings": "premium", "insider": "premium", "institutional": "premium"}
TTL = {"fundamentals": 6 * 3600, "earnings": 3600, "insider": 6 * 3600, "institutional": 12 * 3600}
INSIDER_WINDOW_DAYS = 90
_cache: Dict[str, Tuple[float, Any]] = {}


class FdnError(Exception):
    pass


class NotConfigured(FdnError):
    pass


class PremiumRequired(FdnError):
    pass


def configured() -> bool:
    return bool(os.getenv("FDN_API_KEY"))


def tier() -> str:
    t = os.getenv("FDN_TIER", "standard").strip().lower()
    return t if t in TIERS else "standard"


def allowed(feature: str) -> bool:
    return TIERS.index(tier()) >= TIERS.index(FEATURES[feature])


def status() -> dict:
    return {"configured": configured(), "tier": tier() if configured() else None,
            "features": {f: (configured() and allowed(f)) for f in FEATURES},
            "note": None if configured() else "No FDN_API_KEY configured: enrichment is off."}


def _send(url: str, params: dict) -> httpx.Response:
    with httpx.Client(timeout=10) as c:
        return c.get(url, params=params)


def _get(path: str, params: Optional[dict] = None) -> Any:
    if not configured():
        raise NotConfigured("fdnpy key is not configured")
    q = dict(params or {})
    q["key"] = os.environ["FDN_API_KEY"]
    try:
        r = _send(BASE + path, q)
    except httpx.HTTPError as e:  # type only: the exception text can contain the full URL with the key
        raise FdnError(f"financialdata.net request failed ({type(e).__name__})") from None
    if r.status_code in (401, 403):
        raise FdnError(f"financialdata.net refused the key or tier ({r.status_code})")
    if r.status_code == 429:
        raise FdnError("financialdata.net rate limit reached")
    if r.status_code >= 400:
        raise FdnError(f"financialdata.net request failed ({r.status_code})")
    try:
        data = r.json()
    except ValueError:
        raise FdnError("financialdata.net returned a non-JSON response") from None
    return data if isinstance(data, list) else []


def _cached(feature: str, key: str, fn):
    now = time.time()
    hit = _cache.get(key)
    if hit and now - hit[0] < TTL[feature]:
        return hit[1]
    val = fn()
    _cache[key] = (now, val)
    return val


def _need(feature: str):
    if not configured():
        raise NotConfigured("fdnpy key is not configured")
    if not allowed(feature):
        raise PremiumRequired(f"{feature} needs the Premium plan")


def clean_symbol(symbol: str) -> str:
    s = (symbol or "").strip().upper()
    if not TICKER_RE.match(s):
        raise ValueError("invalid symbol")
    return s


def _num(v) -> Optional[float]:
    return round(float(v), 4) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


# ---- fundamentals (standard) --------------------------------------------------------------------------------------
METRIC_FIELDS = ("earnings_per_share", "price_to_earnings_ratio", "forward_price_to_earnings_ratio", "price_to_book_ratio",
                 "price_earnings_to_growth_ratio", "dividend_yield", "debt_to_equity_ratio", "return_on_equity",
                 "free_cash_flow", "ebitda", "enterprise_value", "one_year_beta")


def fundamentals(symbol: str) -> dict:
    sym = clean_symbol(symbol)
    _need("fundamentals")

    def build():
        metrics = _get("key-metrics", {"identifier": sym})
        info = _get("company-information", {"identifier": sym})
        latest = max(metrics, key=lambda m: str(m.get("period_end_date") or ""), default=None)
        i = info[0] if info else {}
        return {"symbol": sym, "name": (latest or i).get("registrant_name"), "industry": i.get("industry"),
                "exchange": i.get("exchange"), "marketCap": _num(i.get("market_cap")),
                "employees": i.get("number_of_employees"), "website": i.get("website"),
                "fiscalYear": latest.get("fiscal_year") if latest else None,
                "periodEnd": latest.get("period_end_date") if latest else None,
                "metrics": {k: _num(latest.get(k)) for k in METRIC_FIELDS} if latest else {},
                "empty": latest is None and not i}
    return {**_cached("fundamentals", f"f:{sym}", build), "source": "financialdata.net", "context_only": True}


# ---- earnings calendar (premium) ----------------------------------------------------------------------------------
def earnings(symbols: List[str], days: int = 7, today: Optional[date] = None) -> dict:
    _need("earnings")
    want = {clean_symbol(s) for s in symbols}
    start = today or datetime.utcnow().date()
    days = max(1, min(int(days), 14))
    out: List[dict] = []
    for n in range(days):
        d = start + timedelta(days=n)
        if d.weekday() >= 5:
            continue
        rows = _cached("earnings", f"e:{d}", lambda d=d: _get("earnings-calendar", {"date": d.isoformat()}))
        for r in rows:
            if str(r.get("trading_symbol", "")).upper() in want:
                out.append({"symbol": r["trading_symbol"].upper(), "name": r.get("registrant_name"),
                            "reportDate": r.get("report_date"), "callTime": r.get("conference_call_time"),
                            "quarter": r.get("fiscal_quarter_end_date"), "epsForecast": _num(r.get("earnings_per_share_forecast"))})
    out.sort(key=lambda x: (x["reportDate"] or "", x["symbol"]))
    return {"from": start.isoformat(), "days": days, "items": out, "source": "financialdata.net",
            "note": "Calendar times are US Eastern. Context only.", "context_only": True}


# ---- insider / institutional (premium) ----------------------------------------------------------------------------
def _insider_rows(sym: str) -> List[dict]:
    return _cached("insider", f"i:{sym}", lambda: _get("insider-transactions", {"identifier": sym}))


def insider_summary(sym: str, today: Optional[date] = None) -> dict:
    """Open-market buys (P) and sells (S) in the last 90 days. Grants, option exercises and the rest are ignored."""
    cutoff = ((today or datetime.utcnow().date()) - timedelta(days=INSIDER_WINDOW_DAYS)).isoformat()
    buys = sells = 0.0
    recent: List[dict] = []
    for r in _insider_rows(sym):
        if str(r.get("transaction_date") or "") < cutoff or r.get("is_derivatives_transaction"):
            continue
        code = r.get("transaction_code")
        amt, px = r.get("amount_of_securities"), r.get("price_per_security")
        value = amt * px if isinstance(amt, (int, float)) and isinstance(px, (int, float)) else 0.0
        if code == "P":
            buys += value
        elif code == "S":
            sells += value
        else:
            continue
        recent.append({"date": r.get("transaction_date"), "insider": r.get("insider_name"), "role": r.get("relationship_to_issuer"),
                       "type": "buy" if code == "P" else "sell", "shares": amt, "price": _num(px), "value": round(value)})
    recent.sort(key=lambda x: x["date"] or "", reverse=True)
    net = buys - sells
    return {"symbol": sym, "windowDays": INSIDER_WINDOW_DAYS, "buyValue": round(buys), "sellValue": round(sells),
            "netValue": round(net), "bias": "buying" if net > 0 else ("selling" if net < 0 else "flat"), "recent": recent[:10]}


def institutional(sym: str) -> dict:
    rows = _cached("institutional", f"h:{sym}", lambda: _get("institutional-holdings", {"identifier": sym}))
    rows = sorted(rows, key=lambda r: -(r.get("market_value") or 0))[:10]
    return {"symbol": sym, "top": [{"investor": r.get("investor_name"), "period": r.get("period_of_report"),
                                    "shares": r.get("amount_of_securities"), "value": _num(r.get("market_value")),
                                    "weight": _num(r.get("portfolio_weight"))} for r in rows]}


def activity(symbol: str) -> dict:
    sym = clean_symbol(symbol)
    _need("insider")
    return {**insider_summary(sym), "institutional": institutional(sym)["top"], "source": "financialdata.net", "context_only": True}


def radar(symbols: List[str]) -> dict:
    """One insider summary per watchlist symbol, for the radar column. A per-symbol failure shows up as that row's error."""
    _need("insider")
    rows = []
    for s in symbols:
        sym = clean_symbol(s)
        try:
            x = insider_summary(sym)
            rows.append({"symbol": sym, "bias": x["bias"], "netValue": x["netValue"], "buyValue": x["buyValue"], "sellValue": x["sellValue"]})
        except FdnError as e:
            rows.append({"symbol": sym, "error": str(e)})
    return {"windowDays": INSIDER_WINDOW_DAYS, "items": rows, "source": "financialdata.net", "context_only": True}

"""Rule-based paper-trade recommendation.

Deterministic: the top attention signal from the latest forum-mention snapshot becomes the
recommendation, with the reasons spelled out from the numbers. No AI output is used to pick the
symbol, and nothing here places an order on its own - the user clicks the paper-trade button and
the paper-order route submits exactly one small order to the Alpaca PAPER account.
"""
from __future__ import annotations

from typing import List, Optional

from app.trading import signals

SUGGESTED_QTY = 1  # one share: the button is for trying the paper flow, not sizing a position

DISCLAIMER = ("Paper trading only. Attention is not trade advice; the Alpaca paper account uses fake money. "
              "The auto-trade loop stays off - an order is placed only when you click the button.")


def recommend(rows: List[dict], is_tradable=None) -> Optional[dict]:
    """rows: raw per-source mention rows from social.latest_rows(). Returns the recommendation or None.
    is_tradable(symbol) -> True/False/None (unknown): the pick skips symbols Alpaca cannot trade
    (False); unknown keeps the symbol eligible so a broker outage never blanks the page."""
    agg = signals.aggregate_mentions(rows)
    sigs = signals.scan(agg[:25])
    if not sigs:
        return None
    top = None
    fallback = None
    for s in sigs:
        if is_tradable is None:
            top = s
            break
        t = is_tradable(s["ticker"])
        if t is True:
            top = s
            break
        if t is None and fallback is None:
            fallback = s  # tradability unknown: usable only if nothing is confirmed tradable
    if top is None:
        top = fallback
    if top is None:
        return None  # every signal is an asset Alpaca cannot trade
    name = top.get("name") or top["ticker"]
    change = top["mentions"] - top["baseline"]
    change_pct = round((top["mentions"] / top["baseline"] - 1) * 100) if top["baseline"] else None
    return {
        "symbol": top["ticker"],
        "name": name,
        "side": "buy",
        "suggestedQty": SUGGESTED_QTY,
        "strength": top["strength"],
        "attentionRatio": top["ratio"],
        "mentions": top["mentions"],
        "mentions24hAgo": top["baseline"],
        "reasons": [
            f"Highest attention signal on the tracked forums ({top['strength']}).",
            f"{top['mentions']} mentions vs {top['baseline']} 24h ago "
            f"({'+' if change >= 0 else ''}{change}, {change_pct}%)." if change_pct is not None
            else f"{top['mentions']} mentions in the latest snapshot.",
            "Ranked by attention ratio, the same deterministic rule as the signals list.",
        ],
        "runnerUps": [s["ticker"] for s in sigs if s is not top][:3],
        "disclaimer": DISCLAIMER,
    }

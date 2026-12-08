"""Indicators over a list of bars ({"c": close, ...}). Same method as the original dashboard:
SMA20, EMA20, RSI14 (simple rolling), MACD 12/26/9, Bollinger 20/2."""
from __future__ import annotations

from math import sqrt
from typing import List, Optional

METHOD = "SMA20, EMA20, RSI14 simple rolling, MACD12/26/9, Bollinger20/2"


def _ema(closes: List[float], period: int) -> List[float]:
    out: List[float] = []
    v = closes[0] if closes else 0.0
    k = 2 / (period + 1)
    for i, x in enumerate(closes):
        v = x if i == 0 else x * k + v * (1 - k)
        out.append(v)
    return out


def compute(bars: List[dict]) -> dict:
    closes = [float(b["c"]) for b in bars]
    n = len(closes)
    sma: List[Optional[float]] = [None if i < 19 else sum(closes[i - 19:i + 1]) / 20 for i in range(n)]
    rsi: List[Optional[float]] = []
    for i in range(n):
        if i < 14:
            rsi.append(None)
            continue
        gain = loss = 0.0
        for k in range(i - 13, i + 1):
            d = closes[k] - closes[k - 1]
            gain += max(0.0, d)
            loss += max(0.0, -d)
        rsi.append((50.0 if gain == 0 else 100.0) if loss == 0 else 100 - 100 / (1 + gain / loss))
    e12, e26 = _ema(closes, 12), _ema(closes, 26)
    macd = [a - b for a, b in zip(e12, e26)]
    sig = macd[0] if macd else 0.0
    macd_signal: List[float] = []
    for i, v in enumerate(macd):
        sig = v if i == 0 else v * 0.2 + sig * 0.8
        macd_signal.append(sig)
    boll: List[Optional[dict]] = []
    for i in range(n):
        if i < 19:
            boll.append(None)
            continue
        m = sma[i]
        sd = sqrt(sum((x - m) ** 2 for x in closes[i - 19:i + 1]) / 20)
        boll.append({"upper": m + 2 * sd, "lower": m - 2 * sd})
    return {"sma20": sma, "ema20": _ema(closes, 20), "rsi14": rsi, "macd": macd, "macdSignal": macd_signal,
            "bollinger": boll, "method": METHOD}

"""Date helpers ported from trafic server/src/util/dates.ts. All API dates are YYYY-MM-DD (UTC days)."""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import List, Optional, Tuple

Range = Tuple[str, str]  # (from, to)

_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def today() -> str:
    return date.today().isoformat()


def add_days(day: str, n: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=n)).isoformat()


def days_between(frm: str, to: str) -> int:
    return (date.fromisoformat(to) - date.fromisoformat(frm)).days


def each_day(frm: str, to: str) -> List[str]:
    out, d, i = [], frm, 0
    while d <= to and i < 3700:
        out.append(d)
        d, i = add_days(d, 1), i + 1
    return out


def is_day(s: str) -> bool:
    if not _DAY_RE.match(s or ""):
        return False
    try:
        date.fromisoformat(s)
        return True
    except ValueError:
        return False


def previous_range(r: Range) -> Range:
    """Previous-period comparison range of equal length immediately before r."""
    length = days_between(r[0], r[1]) + 1
    return (add_days(r[0], -length), add_days(r[0], -1))


def year_ago_range(r: Range) -> Range:
    def shift(d: str) -> str:
        y, m, dd = (int(x) for x in d.split("-"))
        try:
            return date(y - 1, m, dd).isoformat()
        except ValueError:  # Feb 29 -> Feb 28, matching JS Date rollover behaviour is different; clamp instead
            return date(y - 1, m, 28).isoformat()
    return (shift(r[0]), shift(r[1]))


_PRESETS = {"yesterday": 0, "last-7": 6, "last-28": 27, "last-30": 29, "last-90": 89, "last-12m": 364}


def preset_range(preset: str) -> Optional[Range]:
    """Named presets. GSC data lags ~2 days; presets end at yesterday to stay comparable."""
    if preset not in _PRESETS:
        return None
    end = add_days(today(), -1)
    return (add_days(end, -_PRESETS[preset]), end)

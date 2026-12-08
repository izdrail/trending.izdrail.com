"""Hard rules for the trading section. Alpaca PAPER only. The auto-trade loop is OFF and cannot be turned on from
the app, the API or the UI: there is no code path here that places an order at startup or on a schedule."""
from __future__ import annotations

import os

PAPER_TRADING_URL = "https://paper-api.alpaca.markets/v2"
DATA_URL = "https://data.alpaca.markets"
LIVE_HOSTS = ("api.alpaca.markets",)  # the live trading host (paper is paper-api.alpaca.markets)

# Hardcoded. Not read from the environment, not settable from the API or UI.
AUTO_TRADE_LOOP = False


class LiveTradingForbidden(RuntimeError):
    pass


def check_environment(env: dict | None = None) -> None:
    """Fail loudly if anything is configured that points at live trading. Called on startup."""
    env = os.environ if env is None else env
    for name in ("ALPACA_BASE_URL", "ALPACA_API_URL", "APCA_API_BASE_URL"):
        v = (env.get(name) or "").strip().lower()
        if v and "paper-api.alpaca.markets" not in v:
            raise LiveTradingForbidden(f"{name} is not the Alpaca paper endpoint")
        if any(h in v.replace("paper-api.", "") for h in LIVE_HOSTS) and "paper" not in v:
            raise LiveTradingForbidden(f"{name} points at live trading")
    if str(env.get("ALPACA_LIVE", "")).strip().lower() in ("1", "true", "yes", "on"):
        raise LiveTradingForbidden("ALPACA_LIVE is set; this app is paper-only")
    if str(env.get("PAPER_LOOP", "")).strip() == "1" or str(env.get("AUTO_TRADE_LOOP", "")).strip().lower() in ("1", "true", "yes", "on"):
        # Not an error: the setting is ignored. The loop does not exist in this app.
        from app.core.logging import logger
        logger.warning("trading: loop env flag ignored, the auto-trade loop is disabled in this app")


def paper_url(path: str) -> str:
    """Only ever build trading URLs from the paper base."""
    if not path or path.startswith(("http:", "https:", "//")):
        raise LiveTradingForbidden("trading paths must be relative to the paper API")
    return PAPER_TRADING_URL + "/" + path.lstrip("/")

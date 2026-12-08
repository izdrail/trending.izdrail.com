"""Versioned migrations, run on boot. Append new (version, fn) pairs; never edit an applied one."""
from datetime import datetime
from typing import Callable, List, Tuple

from sqlalchemy import Column, DateTime, Integer, text
from sqlalchemy.engine import Engine

from app.core.logging import logger
from app.db.session import Base


def _v1_initial(engine: Engine) -> None:
    import app.db.legacy_models  # noqa: F401
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def _v2_instagram(engine: Engine) -> None:
    """Additive: create the ig_* tables (create_all skips tables that already exist)."""
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def _v3_watchlist_alerts(engine: Engine) -> None:
    """Additive: watchlist_keywords + alerts (create_all skips tables that already exist)."""
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def _v4_trading_social(engine: Engine) -> None:
    """Additive: trading_social_snapshots (create_all skips tables that already exist)."""
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=engine)


MIGRATIONS: List[Tuple[int, Callable[[Engine], None]]] = [
    (1, _v1_initial),
    (2, _v2_instagram),
    (3, _v3_watchlist_alerts),
    (4, _v4_trading_social),
]


def run_migrations(engine: Engine) -> int:
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, applied_at TIMESTAMP)"))
        applied = {r[0] for r in conn.execute(text("SELECT version FROM schema_migrations"))}
    latest = 0
    for version, fn in sorted(MIGRATIONS):
        latest = version
        if version in applied:
            continue
        logger.info("applying migration %s", version)
        fn(engine)
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO schema_migrations (version, applied_at) VALUES (:v, :t)"),
                         {"v": version, "t": datetime.utcnow()})
    return latest

"""Versioned migrations, run on boot. Append new (version, fn) pairs; never edit an applied one."""
from datetime import datetime
from typing import Callable, List, Tuple

from sqlalchemy import Column, DateTime, Integer, inspect, text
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


def _v5_trading_watchlist(engine: Engine) -> None:
    """Additive: trading_watchlist, seeded with SPY."""
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO trading_watchlist (symbol, added_at) SELECT 'SPY', :t WHERE NOT EXISTS "
                          "(SELECT 1 FROM trading_watchlist WHERE symbol = 'SPY')"), {"t": datetime.utcnow()})


def _v6_watchlist_uec(engine: Engine) -> None:
    """Seed UEC (Uranium Energy Corp, confirmed by Stefan 2026-12-08)."""
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO trading_watchlist (symbol, added_at) SELECT 'UEC', :t WHERE NOT EXISTS "
                          "(SELECT 1 FROM trading_watchlist WHERE symbol = 'UEC')"), {"t": datetime.utcnow()})


def _v7_trading_posts(engine: Engine) -> None:
    """Additive: trading_posts + trading_scrape_status."""
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def _v8_traffic(engine: Engine) -> None:
    """Additive: the tr_* traffic tables (create_all skips tables that already exist)."""
    import app.traffic.models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def _v9_shorts_studio(engine: Engine) -> None:
    """Additive: shorts_projects linkage table (create_all skips tables that already exist)."""
    import app.db.models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def _v10_shorts_creation_receipts(engine: Engine) -> None:
    columns = {c["name"] for c in inspect(engine).get_columns("shorts_projects")}
    with engine.begin() as conn:
        if "creation_key" not in columns:
            conn.execute(text("ALTER TABLE shorts_projects ADD COLUMN creation_key VARCHAR(36)"))
        if "creation_request" not in columns:
            conn.execute(text("ALTER TABLE shorts_projects ADD COLUMN creation_request JSON"))


def _v11_shorts_mirror_projection(engine: Engine) -> None:
    columns = {c["name"] for c in inspect(engine).get_columns("shorts_projects")}
    with engine.begin() as conn:
        duplicates = conn.execute(text("SELECT 1 FROM shorts_projects WHERE creation_key IS NOT NULL "
                                       "GROUP BY creation_key HAVING count(*) > 1 LIMIT 1")).first()
        if duplicates:
            raise RuntimeError("Duplicate Shorts operation keys: resolve before applying v11")
        for name, data_type in (("mirror_checked_at", "DATETIME"), ("mirror_sequence", "INTEGER"),
                                ("readiness", "VARCHAR(20)"), ("output_version", "VARCHAR(12)"),
                                ("thumbnail_ready", "INTEGER"), ("generated_at", "DATETIME")):
            if name not in columns:
                conn.execute(text(f"ALTER TABLE shorts_projects ADD COLUMN {name} {data_type}"))
        conn.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_shorts_creation_key ON shorts_projects(creation_key) "
                          "WHERE creation_key IS NOT NULL"))


MIGRATIONS: List[Tuple[int, Callable[[Engine], None]]] = [
    (1, _v1_initial),
    (2, _v2_instagram),
    (3, _v3_watchlist_alerts),
    (4, _v4_trading_social),
    (5, _v5_trading_watchlist),
    (6, _v6_watchlist_uec),
    (7, _v7_trading_posts),
    (8, _v8_traffic),
    (9, _v9_shorts_studio),
    (10, _v10_shorts_creation_receipts),
    (11, _v11_shorts_mirror_projection),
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

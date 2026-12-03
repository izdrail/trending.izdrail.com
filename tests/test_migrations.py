from sqlalchemy import create_engine, inspect

from app.db.migrations import MIGRATIONS, run_migrations


def test_migrations_apply_once_and_create_tables(tmp_path):
    e = create_engine(f"sqlite:///{tmp_path}/m.db")
    assert run_migrations(e) == max(v for v, _ in MIGRATIONS)
    assert run_migrations(e) == max(v for v, _ in MIGRATIONS)  # idempotent
    names = set(inspect(e).get_table_names())
    assert {"topics", "signals", "snapshots", "articles", "questions", "videos", "provider_runs", "ai_insights",
            "api_requests", "comparisons", "schema_migrations"} <= names


def test_signal_indexes_exist(tmp_path):
    e = create_engine(f"sqlite:///{tmp_path}/m2.db")
    run_migrations(e)
    idx = {i["name"] for i in inspect(e).get_indexes("signals")}
    assert {"ix_signals_topic_time", "ix_signals_provider_time", "ix_signals_geo_time"} <= idx

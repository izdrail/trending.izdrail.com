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


def test_v11_observation_projection_is_additive_and_guards_duplicate_operation_keys(tmp_path):
    from sqlalchemy import text
    from sqlalchemy.exc import IntegrityError
    from app.db.migrations import _v11_shorts_mirror_projection
    import pytest
    engine = create_engine(f'sqlite:///{tmp_path}/prior.db')
    with engine.begin() as conn:
        conn.execute(text('CREATE TABLE shorts_projects (id INTEGER PRIMARY KEY, article_id INTEGER, remote_project_id TEXT, creation_key TEXT, creation_request JSON)'))
        conn.execute(text("INSERT INTO shorts_projects VALUES (1, 15, 'linked', 'existing-operation', :request)"),
                     {"request": '{"saved":true}'})
    _v11_shorts_mirror_projection(engine)
    _v11_shorts_mirror_projection(engine)
    with engine.begin() as conn:
        before = tuple(conn.execute(text('SELECT id,article_id,remote_project_id,creation_key,creation_request,mirror_sequence FROM shorts_projects')).one())
        assert before == (1,15,'linked','existing-operation','{"saved":true}',None)
        with pytest.raises(IntegrityError):
            conn.execute(text("INSERT INTO shorts_projects(id,creation_key) VALUES(2,'existing-operation')"))
        conn.execute(text('INSERT INTO shorts_projects(id) VALUES(2),(3)'))
    assert any(i['unique'] and i['name']=='uq_shorts_creation_key' for i in inspect(engine).get_indexes('shorts_projects'))

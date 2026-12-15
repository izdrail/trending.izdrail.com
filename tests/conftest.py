import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="trending-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["DATA_DIR"] = _tmp
os.environ.pop("ADMIN_API_KEY", None)
for _k in ("AUTH_USERNAME", "AUTH_PASSWORD", "AUTH_SECRET", "AUTH_SESSION_HOURS", "AUTH_COOKIE_SECURE"):
    os.environ.pop(_k, None)

import pytest  # noqa: E402

from app.db.migrations import run_migrations  # noqa: E402
from app.db.session import Base, SessionLocal, engine  # noqa: E402
import app.db.models  # noqa: E402,F401
import app.db.legacy_models  # noqa: E402,F401

run_migrations(engine)


@pytest.fixture()
def db():
    s = SessionLocal()
    try:
        yield s
    finally:
        s.close()
        with engine.begin() as conn:
            for t in reversed(Base.metadata.sorted_tables):
                conn.execute(t.delete())


@pytest.fixture()
def clean_registry():
    from app.providers import registry
    saved = dict(registry._REGISTRY)
    registry.clear_registry()
    yield registry
    registry._REGISTRY.clear()
    registry._REGISTRY.update(saved)


@pytest.fixture(autouse=True)
def _kabo_fixture_is_a_dated_snapshot(monkeypatch):
    # The kabo fixtures are snapshots from 2026-12-04. The production staleness guard (72h) is exercised in
    # test_instagram_audio_kabo.py; everywhere else the fixture must not expire as the calendar moves.
    from datetime import timedelta
    from app.providers.impl import instagram_audio_kabo as kb
    monkeypatch.setattr(kb, "MAX_SNAPSHOT_AGE", timedelta(days=36500))

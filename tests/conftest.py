import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="trending-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["SCHEDULER_ENABLED"] = "false"
os.environ["DATA_DIR"] = _tmp
os.environ.pop("ADMIN_API_KEY", None)
for _k in ("AUTH_USERNAME", "AUTH_PASSWORD", "AUTH_SECRET", "AUTH_SESSION_HOURS"):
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

from sqlalchemy import inspect

from app.core import instagram as ig
from app.db.migrations import MIGRATIONS
from app.db.session import engine
from app.providers.base import ProviderStatus
from app.providers.registry import discover, get_provider

discover()


def test_instagram_tables_exist_after_migration():
    names = set(inspect(engine).get_table_names())
    assert {"ig_hashtags", "ig_media_obs", "ig_audio", "ig_audio_rank_obs", "ig_terms"} <= names
    assert [v for v, _ in MIGRATIONS] == sorted({v for v, _ in MIGRATIONS})


def test_ig_tables_have_no_username_or_caption_columns():
    for t in ("ig_hashtags", "ig_media_obs", "ig_audio", "ig_audio_rank_obs", "ig_terms"):
        cols = {c["name"] for c in inspect(engine).get_columns(t)}
        assert not cols & {"username", "caption", "views", "view_count"}, (t, cols)


def test_providers_unavailable_without_env_and_available_with_it():
    full = {"INSTAGRAM_ENABLED": "true", "IG_ACCESS_TOKEN": "x", "IG_USER_ID": "1"}
    for name in (ig.PROVIDER_HASHTAG, ig.PROVIDER_AUDIO):
        p = get_provider(name)
        assert p.status({}) == ProviderStatus.UNAVAILABLE
        assert p.status({"IG_ACCESS_TOKEN": "x", "IG_USER_ID": "1"}) == ProviderStatus.UNAVAILABLE  # not enabled
        assert p.status(full) == ProviderStatus.AVAILABLE
        assert p.status(full, enabled=False) == ProviderStatus.DISABLED


def test_contract_labels_are_valid_and_unavailable_metrics_are_not_metrics():
    from app.providers.dto import MetricType
    allowed = {m.value for m in MetricType}
    assert all(t in allowed for t, _ in ig.METRICS.values())
    assert not set(ig.UNAVAILABLE) & set(ig.METRICS)
    assert ig.WATCHLIST_SIZE <= ig.MAX_UNIQUE_HASHTAGS_PER_7D


def test_migration_is_idempotent(db):
    from app.db.migrations import run_migrations
    assert run_migrations(engine) == max(v for v, _ in MIGRATIONS)

"""Step 1 tests: traffic model constraints and upsert idempotency."""
import pytest
from sqlalchemy.exc import IntegrityError

from app.traffic import models as m
from app.traffic.upsert import upsert_row


@pytest.fixture()
def website(db):
    w = m.TrWebsite(domain="example.com", display_name="Example")
    db.add(w)
    db.commit()
    return w


def test_website_domain_unique(db, website):
    db.add(m.TrWebsite(domain="example.com", display_name="Dupe"))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_gsc_daily_natural_key(db, website):
    row = dict(website_id=website.id, date="2026-12-01", source="gsc", clicks=1, impressions=2, ctr=0.5, position=3.0)
    db.add(m.TrGscDaily(**row))
    db.commit()
    db.add(m.TrGscDaily(**row))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_provider_property_unique_per_provider(db):
    db.add(m.TrProviderProperty(provider="ga4", external_id="123"))
    db.commit()
    db.add(m.TrProviderProperty(provider="ga4", external_id="123"))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
    # same external id under another provider is fine
    db.add(m.TrProviderProperty(provider="gsc", external_id="123"))
    db.commit()


def test_upsert_inserts_then_updates_same_row(db, website):
    natural = dict(website_id=website.id, date="2026-12-01", source="bing")
    upsert_row(db, m.TrBingDaily, natural, {"clicks": 3, "impressions": 10})
    db.commit()
    first = db.query(m.TrBingDaily).filter_by(**natural).one()
    assert first.clicks == 3

    upsert_row(db, m.TrBingDaily, natural, {"clicks": 9, "impressions": 42})
    db.commit()
    rows = db.query(m.TrBingDaily).filter_by(**natural).all()
    assert len(rows) == 1
    assert rows[0].id == first.id
    assert rows[0].clicks == 9
    assert rows[0].impressions == 42


def test_upsert_gsc_query_dimension_key(db, website):
    natural = dict(website_id=website.id, date="2026-12-02", query="rainwater tank", source="gsc")
    upsert_row(db, m.TrGscQuery, natural, {"clicks": 1, "impressions": 20, "ctr": 0.05, "position": 11.0})
    db.commit()
    upsert_row(db, m.TrGscQuery, natural, {"clicks": 2, "impressions": 30, "ctr": 0.066, "position": 10.5})
    db.commit()
    assert db.query(m.TrGscQuery).filter_by(website_id=website.id).count() == 1
    # a different query on the same day is a different row
    upsert_row(db, m.TrGscQuery, dict(natural, query="water tank"), {"clicks": 0, "impressions": 5, "ctr": 0.0, "position": 20.0})
    db.commit()
    assert db.query(m.TrGscQuery).filter_by(website_id=website.id).count() == 2


def test_alert_fingerprint_and_defaults(db, website):
    a = m.TrAlert(website_id=website.id, severity="warning", title="drop", fingerprint="abc123")
    db.add(a)
    db.commit()
    assert a.status == "open"
    assert a.created_at is not None


def test_yandex_host_summary_single_row_per_site(db, website):
    db.add(m.TrYandexHostSummary(website_id=website.id, sqi=12.5))
    db.commit()
    db.add(m.TrYandexHostSummary(website_id=website.id, sqi=99.0))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_indexnow_key_single_row_per_site(db, website):
    db.add(m.TrIndexNowKey(website_id=website.id, key="k" * 32))
    db.commit()
    db.add(m.TrIndexNowKey(website_id=website.id, key="x" * 32))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()

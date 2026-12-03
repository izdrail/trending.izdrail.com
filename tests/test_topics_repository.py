from datetime import datetime

from app.db.models import ArticleRow, QuestionRow, SignalRow, Topic, TopicAlias
from app.db.repository import save_result
from app.providers.dto import Article, CollectionResult, MetricType, Question, Signal
from app.services.topics import get_or_create_topic, normalize_keyword, slugify

T = datetime(2026, 12, 3, 12, 0)


def test_normalize_and_slug():
    assert normalize_keyword("  Laravel   13!! ") == "laravel 13"
    assert normalize_keyword("ＬＡＲＡＶＥＬ") == "laravel"
    assert slugify("Laravel 13") == "laravel-13"
    assert normalize_keyword("") == ""


def test_duplicate_topics_collapse(db):
    a = get_or_create_topic(db, "Laravel 13", "technology")
    b = get_or_create_topic(db, "laravel  13 ")
    db.commit()
    assert a.id == b.id
    assert db.query(Topic).count() == 1
    assert db.query(TopicAlias).count() == 1


def test_save_result_is_idempotent(db):
    sig = Signal(provider="p", keyword="Laravel 13", metric_name="rank", metric_type=MetricType.DERIVED, value=1, captured_at=T)
    art = Article(provider="p", url="https://x.test/a", title="Hello", keyword="laravel 13")
    q = Question(provider="p", text="what is laravel 13?", keyword="laravel 13", captured_at=T)
    res = CollectionResult(signals=[sig, sig], articles=[art], questions=[q])
    first = save_result(db, res)
    second = save_result(db, res)
    assert first == {"signals": 1, "articles": 1, "questions": 1, "videos": 0}
    assert second == {"signals": 0, "articles": 0, "questions": 0, "videos": 0}
    assert db.query(SignalRow).count() == 1 and db.query(ArticleRow).count() == 1 and db.query(QuestionRow).count() == 1
    assert db.query(SignalRow).one().metric_type == "derived"
    assert db.query(Topic).count() == 1  # same topic reused across kinds

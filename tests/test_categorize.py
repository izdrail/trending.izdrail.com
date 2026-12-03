from app.services.categorize import infer_category
from app.services.topics import backfill_categories, get_or_create_topic


def test_infer_whole_word_and_camelcase():
    assert infer_category("OpenAI releases new GPT model") == "ai"
    assert infer_category("#SpotifyWrapped") == "entertainment"
    assert infer_category("Bitcoin ETF inflows hit record") == "finance"
    assert infer_category("Why my cronjob does not start") == "software-development"
    assert infer_category("Michael Caine") is None          # no guess
    assert infer_category("Cartwheel") is None              # 'car' must be a whole word


def test_new_topic_gets_inferred_category_and_provider_category_wins(db):
    assert get_or_create_topic(db, "NASA telescope finds planet").category == "science"
    assert get_or_create_topic(db, "NASA telescope news", "technology").category == "technology"


def test_backfill(db):
    from app.db.models import Topic
    db.add(Topic(slug="x-election", name="Election results tonight"))
    db.add(Topic(slug="michael-caine", name="Michael Caine"))
    db.commit()
    assert backfill_categories(db) == 1
    assert db.query(Topic).filter_by(slug="x-election").one().category == "politics"


def test_news_and_sport_vocabulary_round_two():
    from app.services.categorize import infer_category as c
    assert c("Russian strikes hit Kharkiv and Kyiv") == "politics"
    assert c("Labour plans wider BBC licence fee") == "politics"
    assert c("lewis hamilton abu dhabi grand prix") == "sports"
    assert c("aj allmendinger nebraska racing sponsorship") == "sports"
    assert c("met office uk winter outlook") == "environment"
    assert c("Dune: Part Three premiere") == "entertainment"
    assert c("Amanda Seyfried") is None and c("Friday") is None  # people and bare words stay uncategorised

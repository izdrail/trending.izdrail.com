from datetime import datetime, timedelta

import httpx

from app.db.models import ArticleRow, QuestionRow, SignalRow, Topic


def seed(db, name="rust lang", values=(10, 11, 10, 12, 11, 10, 60), provider="wikipedia"):
    now = datetime.utcnow()
    t = Topic(slug=name.replace(" ", "-"), name=name, category="technology")
    db.add(t)
    db.flush()
    for i, v in enumerate(values):
        d = now - timedelta(days=len(values) - 1 - i)
        db.add(SignalRow(dedupe_key=f"{name}{provider}{i}", provider=provider, topic_id=t.id, keyword=name,
                         metric_name="pageviews", metric_type="measured", value=v, captured_at=d,
                         source_url=f"https://src.test/{name}"))
    db.add(ArticleRow(url=f"https://news.test/{name}", provider="google_news", title=f"{name} release lands",
                      source="Example Times", published_at=now, topic_id=t.id, keyword=name))
    db.add(QuestionRow(dedupe_key=f"q{name}", provider="autocomplete", text=f"is {name} worth learning",
                       topic_id=t.id, keyword=name, captured_at=now))
    db.commit()
    return t


def llm_transport(reply, calls=None):
    """MockTransport answering /api/chat with `reply` (str or callable(body)->str)."""
    import json

    def handler(req):
        body = json.loads(req.content)
        if calls is not None:
            calls.append(body)
        text = reply(body) if callable(reply) else reply
        return httpx.Response(200, json={"message": {"content": text}})

    return httpx.MockTransport(handler)

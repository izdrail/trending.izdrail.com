"""Evidence retrieval from DB rows + guards that keep model output grounded.

Every fact handed to the model is a tagged line ([S3] signal stat, [A7] article, [Q2] question, [V1] video).
Numbers in model output must appear in the evidence; otherwise the answer is rejected and a deterministic
summary built from the same rows is returned instead.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Set, Tuple

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.ai.config import ai_settings
from app.db.models import ArticleRow, QuestionRow, SignalRow, Topic, TopicAlias, VideoRow
from app.services.scoring import growth_pct, mean, zscore
from app.services.topics import normalize_keyword

RANGE_DAYS = {"24h": 1, "7d": 7, "30d": 30, "90d": 90, "12m": 365}
TAG_RE = re.compile(r"\[([SAQVT]\d+)\]")
# Models cite as [S5], (S5, A7), [S5, S6] or a bare S5: all are citations, never metric values.
TAG_GROUP_RE = re.compile(r"[\[(]\s*(?:[SAQVT]\d+\s*[,;&]?\s*(?:and\s+)?)+[\])]")
BARE_TAG_RE = re.compile(r"\b[SAQVT]\d+\b")


def _drop_tags(text: str) -> str:
    return BARE_TAG_RE.sub("", TAG_GROUP_RE.sub("", text))
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


@dataclass
class Fact:
    tag: str
    text: str
    type: str          # signal | article | question | video
    id: int
    url: Optional[str] = None


@dataclass
class Evidence:
    topic: Optional[Topic] = None
    facts: List[Fact] = field(default_factory=list)
    range: str = "30d"

    @property
    def empty(self) -> bool:
        return not self.facts

    def render(self) -> str:
        return "\n".join(f"[{f.tag}] {f.text}" for f in self.facts)

    def sources(self, tags: Optional[Set[str]] = None) -> List[dict]:
        out = []
        for f in self.facts:
            if tags is None or f.tag in tags:
                out.append({"type": f.type, "id": f.id, "url": f.url})
        return out


def _norm_num(s: str) -> str:
    pct = s.endswith("%")
    s = s.rstrip("%").replace(",", "")
    try:
        v = float(s)
        s = str(int(v)) if v == int(v) else repr(round(v, 4))
    except ValueError:
        pass
    return s + ("%" if pct else "")


def numbers_in(text: str) -> Set[str]:
    return {_norm_num(m) for m in NUM_RE.findall(_drop_tags(text))}


def evidence_numbers(ev_text: str, extra: str = "") -> Set[str]:
    nums = set()
    for m in NUM_RE.findall(_drop_tags(ev_text + " " + extra)):
        raw = m.rstrip("%").replace(",", "")
        n = _norm_num(m)
        nums.add(n)
        nums.add(n.rstrip("%"))
        try:
            v = float(raw)
            for d in (0, 1, 2):
                r = round(v, d)
                nums.add(_norm_num(str(r)))
                nums.add(_norm_num(str(r)) + "%")
            nums.add(_norm_num(str(v)) + "%")
        except ValueError:
            pass
    return nums


def ungrounded_numbers(answer: str, evidence_text: str, extra: str = "") -> List[str]:
    """Numbers in `answer` that are not in the evidence. Bare ints 1-10 (list counts) are tolerated."""
    allowed = evidence_numbers(evidence_text, extra)
    bad = []
    for n in sorted(numbers_in(answer)):
        if n in allowed:
            continue
        if re.fullmatch(r"\d+", n) and 1 <= int(n) <= 10:
            continue
        bad.append(n)
    return bad


def cited_tags(answer: str, evidence: Evidence) -> Set[str]:
    valid = {f.tag for f in evidence.facts}
    return {t for t in BARE_TAG_RE.findall(answer) if t in valid}


def strip_tags(text: str) -> str:
    out = re.sub(r"\s{2,}", " ", _drop_tags(text))
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    out = re.sub(r"([,;])(?:\s*[,;])+", r"\1", out)
    out = re.sub(r",\s*([.!?])", r"\1", out).strip()
    out = re.sub(r"[,\s]+(?:and|or|but|with|including|plus|as well as)\s*([.!?])", r"\1", out, flags=re.I)  # conjunction left dangling by a removed tag
    out = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), out)  # repair sentence starts after a tag was removed
    return out


def find_topic(db: Session, keyword: str) -> Optional[Topic]:
    norm = normalize_keyword(keyword)
    if not norm:
        return None
    alias = db.query(TopicAlias).filter(TopicAlias.alias == norm).first()
    if alias:
        return db.get(Topic, alias.topic_id)
    slug = re.sub(r"[^\w]+", "-", norm, flags=re.UNICODE).strip("-")
    t = db.query(Topic).filter(Topic.slug == slug).first()
    if t:
        return t
    # exact name only: a substring match mapped "python" to an unrelated question title (QA #30)
    return db.query(Topic).filter(func.lower(Topic.name) == keyword.strip().lower()).order_by(Topic.last_seen_at.desc()).first()


def topics_mentioned(db: Session, text: str, limit: int = 2) -> List[Topic]:
    """Topics whose normalised name appears in free text (longest first)."""
    norm = f" {normalize_keyword(text)} "
    found: List[Tuple[int, Topic]] = []
    for t in db.query(Topic).order_by(Topic.last_seen_at.desc()).limit(2000).all():
        n = normalize_keyword(t.name)
        if len(n) >= 3 and f" {n} " in norm:
            found.append((len(n), t))
    found.sort(key=lambda x: -x[0])
    return [t for _, t in found[:limit]]


def signal_series(db: Session, topic_id: int, since: datetime) -> Dict[Tuple[str, str, str], List[SignalRow]]:
    rows = (db.query(SignalRow).filter(SignalRow.topic_id == topic_id, SignalRow.captured_at >= since)
            .order_by(SignalRow.captured_at.asc()).all())
    out: Dict[Tuple[str, str, str], List[SignalRow]] = {}
    for r in rows:
        out.setdefault((r.provider, r.metric_name, r.metric_type), []).append(r)
    return out


def _fmt(v: Optional[float]) -> str:
    if v is None:
        return "n/a"
    return str(int(v)) if float(v) == int(v) else f"{v:.2f}"


def build_evidence(db: Session, topic: Topic, range_: str = "30d", now: Optional[datetime] = None,
                   max_rows: Optional[int] = None) -> Evidence:
    now = now or datetime.utcnow()
    max_rows = max_rows or ai_settings.max_prompt_rows
    since = now - timedelta(days=RANGE_DAYS.get(range_, 30))
    ev = Evidence(topic=topic, range=range_)
    n = 0
    for (prov, metric, mtype), rows in sorted(signal_series(db, topic.id, since).items()):
        vals = [r.value for r in rows if r.value is not None]
        if not vals:
            continue
        n += 1
        last = rows[-1]
        g = growth_pct(vals) if len(vals) >= 2 else None
        z = zscore(vals)
        parts = [f"{prov} {metric} ({mtype}), {range_}: {len(vals)} data points",
                 f"latest {_fmt(vals[-1])} on {last.captured_at:%Y-%m-%d}",
                 f"min {_fmt(min(vals))}", f"max {_fmt(max(vals))}", f"mean {_fmt(round(mean(vals), 2))}"]
        if g is not None:
            parts.append(f"change vs previous half {g}%")
        if z is not None and z not in (float("inf"), float("-inf")):
            parts.append(f"z-score of latest {z}")
        ev.facts.append(Fact(f"S{last.id}", ", ".join(parts), "signal", last.id, last.source_url))
    arts = (db.query(ArticleRow).filter(ArticleRow.topic_id == topic.id).order_by(ArticleRow.published_at.desc()).limit(8).all())
    for a in arts:
        when = f" ({a.published_at:%Y-%m-%d})" if a.published_at else ""
        ev.facts.append(Fact(f"A{a.id}", f"News: \"{a.title}\" by {a.source or 'unknown publisher'}{when}", "article", a.id, a.url))
    qs = db.query(QuestionRow).filter(QuestionRow.topic_id == topic.id).order_by(QuestionRow.captured_at.desc()).limit(10).all()
    for q in qs:
        ev.facts.append(Fact(f"Q{q.id}", f"Question people ask: \"{q.text}\"", "question", q.id, q.source_url))
    vids = db.query(VideoRow).filter(VideoRow.topic_id == topic.id).order_by(VideoRow.captured_at.desc()).limit(5).all()
    for v in vids:
        views = f", {v.views} views" if v.views is not None else ""
        ev.facts.append(Fact(f"V{v.id}", f"Video: \"{v.title}\" on {v.channel or v.provider}{views}", "video", v.id, v.url))
    ev.facts = ev.facts[: max_rows + 0 if max_rows else None]
    return ev

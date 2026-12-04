"""Read model for /api/v2/instagram (U7). Stored rows only, no network. Every number is {value, type, source, n} and
every gap is {value: null, type: "unavailable", reason}; see docs/instagram-api-contract.md."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.core import instagram as ig
from app.db.models import IgAudio, IgAudioRankObs, IgMediaObs, IgTerm, ProviderRun, SignalRow
from app.services import instagram_analytics as an
from app.services.instagram_audio import _audio_key
from app.services.instagram_hashtags import weekly_growth
from app.services.news import freshness

RANGES = {"24h": timedelta(hours=24), "7d": timedelta(days=7), "30d": timedelta(days=30), "90d": timedelta(days=90)}
KABO_ESTIMATES = {"reels_using": "audio_reels_using", "new_24h": "audio_new_24h",
                  "top_reel_median_views": "audio_top_reel_median_views", "like_rate": "audio_top_reel_like_rate"}


def num(value, type_: str, source: Optional[str], n: Optional[int] = None, **extra) -> Dict:
    return {"value": value, "type": type_, "source": source, "n": n, **extra}


def unavailable(reason: str) -> Dict:
    return {"value": None, "type": "unavailable", "reason": reason}


def iso(t: Optional[datetime]) -> Optional[str]:
    return t.isoformat() + "Z" if t else None


def window_start(range_: str) -> datetime:
    return datetime.utcnow() - RANGES.get(range_, RANGES["7d"])


def coverage(state: str, sources: List[str], last: Optional[datetime], note: str) -> Dict:
    return {"state": state, "sources": sources, "last_observed_at": iso(last), "note": note}


def envelope(data, range_: Optional[str], category: Optional[str] = None, **extra) -> Dict:
    meta = {"range": range_, "category": category, "generated_at": iso(datetime.utcnow().replace(microsecond=0))}
    meta.update(extra)
    return {"data": data, "meta": meta}


# ---------------- audio ----------------
def _audio_extra_metrics(db: Session) -> Dict[str, Dict[str, SignalRow]]:
    """Latest kabo estimate row per audio key and metric."""
    out: Dict[str, Dict[str, SignalRow]] = defaultdict(dict)
    rows = (db.query(SignalRow).filter(SignalRow.provider == ig.PROVIDER_AUDIO_KABO, SignalRow.metric_name.in_(list(KABO_ESTIMATES.values())))
            .order_by(SignalRow.captured_at).all())
    for r in rows:
        out[_audio_key(r)][r.metric_name] = r
    return out


def _audio_item(a: IgAudio, obs: List[IgAudioRankObs], est: Dict[str, SignalRow], latest_at: datetime) -> Dict:
    cur = obs[-1]
    series = [(o.observed_at, float(o.rank)) for o in obs if o.source == cur.source]
    mv = an.rank_movement(series)
    item = {"id": a.ig_audio_id, "title": a.title, "artist": a.artist, "audio_type": a.audio_type,
            "rank": num(cur.rank, "measured", cur.source, len(series)),
            "in_latest_list": cur.observed_at == latest_at,
            "rank_movement": num(mv["moved_up"], "derived", cur.source, mv["n"]) if mv else unavailable("Needs two rank observations from the same source."),
            "explanation_id": None}
    for field, metric in KABO_ESTIMATES.items():
        r = est.get(metric)
        item[field] = (num(r.value, "estimate", ig.SOURCE_KABO, None, observed_at=iso(r.captured_at))
                       if r and cur.source == ig.SOURCE_KABO else unavailable(
                           "Only the top 5 rows of the free kabo.sh list carry this figure." if cur.source == ig.SOURCE_KABO
                           else ig.UNAVAILABLE["audio_usage_count"]))
    return item


def audio_list(db: Session, range_: str, sort: str, limit: int, q: Optional[str] = None) -> Dict:
    start = window_start(range_)
    obs_rows = db.query(IgAudioRankObs).filter(IgAudioRankObs.observed_at >= start).order_by(IgAudioRankObs.observed_at).all()
    cov_note = "Audio rank is measured. Reels-using and growth figures are third-party estimates for the top 5 only."
    if not obs_rows:
        return envelope({"items": []}, range_, coverage=coverage("empty", [], None, "No audio observations in this range. The kabo.sh collector is off unless INSTAGRAM_AUDIO_KABO_ENABLED is set."), count=0)
    latest_at = obs_rows[-1].observed_at
    by_audio: Dict[int, List[IgAudioRankObs]] = defaultdict(list)
    for o in obs_rows:
        by_audio[o.audio_id].append(o)
    audios = {a.id: a for a in db.query(IgAudio).filter(IgAudio.id.in_(list(by_audio))).all()}
    est = _audio_extra_metrics(db)
    items = [_audio_item(audios[i], obs, est.get(audios[i].ig_audio_id, {}), latest_at) for i, obs in by_audio.items()]
    if q:
        items = [x for x in items if q.lower() in (x["title"] or "").lower() or q.lower() in (x["artist"] or "").lower()]
    if sort == "momentum":
        items.sort(key=lambda x: -(x["rank_movement"]["value"] if x["rank_movement"]["value"] is not None else -10**9))
    elif sort == "new":
        items.sort(key=lambda x: -(x["new_24h"]["value"] if x["new_24h"]["value"] is not None else -1))
    else:
        items.sort(key=lambda x: (not x["in_latest_list"], x["rank"]["value"]))
    items = items[:limit]
    sources = sorted({o.source for o in obs_rows})
    partial = any(x["reels_using"]["type"] == "unavailable" for x in items)
    return envelope({"items": items}, range_, coverage=coverage("partial" if partial else "live", sources, latest_at, cov_note), count=len(items))


def audio_detail(db: Session, audio_id: str, range_: str) -> Optional[Dict]:
    a = db.query(IgAudio).filter(IgAudio.ig_audio_id == audio_id).first()
    if not a:
        return None
    start = window_start(range_)
    obs = db.query(IgAudioRankObs).filter(IgAudioRankObs.audio_id == a.id, IgAudioRankObs.observed_at >= start).order_by(IgAudioRankObs.observed_at).all()
    latest_at = db.query(IgAudioRankObs.observed_at).order_by(IgAudioRankObs.observed_at.desc()).limit(1).scalar()
    est = _audio_extra_metrics(db).get(a.ig_audio_id, {})
    if not obs:
        return envelope({"item": None, "series": {"rank": [], "reels_using": []}, "snapshots": []}, range_,
                        coverage=coverage("empty", [], None, "No observations for this sound in the range."))
    item = _audio_item(a, obs, est, latest_at)
    reels = (db.query(SignalRow).filter(SignalRow.provider == ig.PROVIDER_AUDIO_KABO, SignalRow.metric_name == "audio_reels_using",
                                        SignalRow.captured_at >= start).order_by(SignalRow.captured_at).all())
    reels = [r for r in reels if _audio_key(r) == a.ig_audio_id]
    daily: Dict[str, IgAudioRankObs] = {}
    for o in obs:
        daily[o.observed_at.date().isoformat()] = o
    return envelope({"item": item,
                     "series": {"rank": [{"t": iso(o.observed_at), "value": float(o.rank), "source": o.source} for o in obs],
                                "reels_using": [{"t": iso(r.captured_at), "value": r.value} for r in reels]},
                     "snapshots": [{"date": d, "rank": o.rank, "source": o.source} for d, o in sorted(daily.items())]},
                    range_, coverage=coverage("live", sorted({o.source for o in obs}), obs[-1].observed_at, "Rank is measured; reels-using is a third-party estimate."))


# ---------------- hashtags ----------------
def _hashtag_rows(db: Session, category: Optional[str]) -> List[SignalRow]:
    q = db.query(SignalRow).filter(SignalRow.provider == ig.PROVIDER_HASHTAG_IGNIX)
    if category:
        q = q.filter(SignalRow.category == category)
    return q.order_by(SignalRow.captured_at).all()


def hashtags_list(db: Session, range_: str, category: Optional[str], sort: str, limit: int, q: Optional[str] = None) -> Dict:
    rows = _hashtag_rows(db, category)
    if not rows:
        return envelope({"items": []}, range_, category, coverage=coverage("empty", [], None, "No hashtag observations yet. The ignix.social collector is weekly and off unless INSTAGRAM_HASHTAG_IGNIX_ENABLED is set."), count=0)
    growth = {g["hashtag"]: g for g in weekly_growth(db, category, limit=10_000)}
    latest: Dict[str, Dict] = {}
    for r in rows:
        d = latest.setdefault(r.keyword, {"weeks": set()})
        if r.metric_name == "hashtag_posts_total":
            d["weeks"].add(r.captured_at)
            if "total" not in d or r.captured_at >= d["total"].captured_at:
                d["total"] = r
        elif r.metric_name.startswith(ig.HASHTAG_RANK_PREFIX):
            if "rank" not in d or r.captured_at >= d["rank"].captured_at:
                d["rank"] = r
    items = []
    for kw, d in latest.items():
        if "total" not in d or (q and q.lower().lstrip("#") not in kw.lower()):
            continue
        t, rk, g = d["total"], d.get("rank"), growth.get(kw)
        items.append({"hashtag": kw, "category": t.category,
                      "total": num(t.value, "estimate", ig.SOURCE_IGNIX, None, rounded=True, as_of=iso(t.captured_at)),
                      "weekly_growth": (num(g["growth_pct"], "derived", ig.SOURCE_IGNIX, g["weeks"], delta=g["delta"], reliable=g["reliable"],
                                            rounding_error=g["rounding_error"]) if g else unavailable("Needs two weekly snapshots.")),
                      "category_rank": num(rk.value, "measured", ig.SOURCE_IGNIX, None, as_of=iso(rk.captured_at)) if rk else unavailable("No rank row."),
                      "size_bucket": (t.extra or {}).get("size"),
                      "sampled_posts_per_hour": unavailable("Needs the Meta hashtag sample (credentials not configured).")})
    if sort == "growth":
        items.sort(key=lambda x: -(x["weekly_growth"]["value"] if x["weekly_growth"]["value"] is not None else -1e9))
    elif sort == "rank":
        items.sort(key=lambda x: (x["category_rank"]["value"] is None, x["category_rank"]["value"] or 0))
    elif sort == "emerging":
        items = [x for x in items if x["weekly_growth"]["value"] and x["weekly_growth"]["value"] > 0 and x["weekly_growth"].get("reliable")]
        items.sort(key=lambda x: -x["weekly_growth"]["value"])
    else:
        items.sort(key=lambda x: -x["total"]["value"])
    items = items[:limit]
    weeks = max(len(d["weeks"]) for d in latest.values())
    last = max(r.captured_at for r in rows)
    state = "partial" if weeks < 2 else "live"
    note = "Totals are third-party rounded estimates. Weekly growth is derived and needs two weekly snapshots." + (" Only one week collected so far." if weeks < 2 else "")
    return envelope({"items": items}, range_, category, coverage=coverage(state, [ig.SOURCE_IGNIX], last, note), count=len(items))


def hashtag_detail(db: Session, name: str, range_: str) -> Optional[Dict]:
    kw = "#" + name.lower().lstrip("#")
    rows = [r for r in db.query(SignalRow).filter(SignalRow.provider == ig.PROVIDER_HASHTAG_IGNIX, SignalRow.keyword == kw)
            .order_by(SignalRow.captured_at).all()]
    if not rows:
        return None
    totals = [r for r in rows if r.metric_name == "hashtag_posts_total"]
    ranks = [r for r in rows if r.metric_name.startswith(ig.HASHTAG_RANK_PREFIX)]
    listing = hashtags_list(db, range_, None, "total", 10_000, kw)["data"]["items"]
    item = next((x for x in listing if x["hashtag"] == kw), None)
    last = max(r.captured_at for r in rows)
    return envelope({"item": item, "series": {"total": [{"t": iso(r.captured_at), "value": r.value} for r in totals],
                                              "rank": [{"t": iso(r.captured_at), "value": r.value, "category": r.metric_name[len(ig.HASHTAG_RANK_PREFIX):]} for r in ranks]},
                     "sample": unavailable("Needs the Meta hashtag sample (credentials not configured).")},
                    range_, coverage=coverage("partial" if len(totals) < 2 else "live", [ig.SOURCE_IGNIX], last, "Weekly third-party snapshots."))


# ---------------- reels / topics (Meta data, U5/U6) ----------------
def reels_list(db: Session, range_: str) -> Dict:
    n = db.query(IgMediaObs.id).count()
    state = "needs_credentials" if n == 0 else "partial"
    note = ("Reel engagement needs the Meta Instagram Graph API (hashtag media sample). No credentials are configured. "
            "Views and engagement rate are never available for public media." if n == 0 else "Sampled-media aggregates are not exposed yet.")
    return envelope({"items": [], "unavailable": {"views": ig.UNAVAILABLE["views"], "engagement_rate": ig.UNAVAILABLE["engagement_rate"]}},
                    range_, coverage=coverage(state, [], None, note), count=0)


def topics_list(db: Session, range_: str) -> Dict:
    n = db.query(IgTerm.id).count()
    state = "needs_credentials" if n == 0 else "partial"
    note = ("Emerging topics need caption terms from the Meta hashtag sample. No credentials are configured." if n == 0
            else "Term scoring is not exposed yet.")
    return envelope({"items": []}, range_, coverage=coverage(state, [], None, note), count=0)


# ---------------- snapshots ----------------
SECTIONS = ("audio", "hashtags", "topics")


def snapshot_dates(db: Session, section: str) -> List[str]:
    if section == "audio":
        rows = db.query(IgAudioRankObs.observed_at).all()
    elif section == "hashtags":
        rows = db.query(SignalRow.captured_at).filter(SignalRow.provider == ig.PROVIDER_HASHTAG_IGNIX, SignalRow.metric_name == "hashtag_posts_total").all()
    else:
        rows = db.query(IgTerm.observed_at).all()
    return sorted({r[0].date().isoformat() for r in rows}, reverse=True)


def snapshot(db: Session, section: str, day: str) -> Dict:
    d0 = datetime.strptime(day, "%Y-%m-%d")
    d1 = d0 + timedelta(days=1)
    if section == "audio":
        rows = (db.query(IgAudioRankObs, IgAudio).join(IgAudio, IgAudio.id == IgAudioRankObs.audio_id)
                .filter(IgAudioRankObs.observed_at >= d0, IgAudioRankObs.observed_at < d1).order_by(IgAudioRankObs.observed_at).all())
        last: Dict[str, tuple] = {}
        for o, a in rows:
            last[a.ig_audio_id] = (o, a)
        items = sorted(({"id": k, "title": a.title, "artist": a.artist, "rank": num(o.rank, "measured", o.source), "observed_at": iso(o.observed_at)}
                        for k, (o, a) in last.items()), key=lambda x: x["rank"]["value"])
    elif section == "hashtags":
        rows = (db.query(SignalRow).filter(SignalRow.provider == ig.PROVIDER_HASHTAG_IGNIX, SignalRow.metric_name == "hashtag_posts_total",
                                           SignalRow.captured_at >= d0, SignalRow.captured_at < d1).all())
        items = sorted(({"hashtag": r.keyword, "category": r.category, "total": num(r.value, "estimate", ig.SOURCE_IGNIX, None, rounded=True)} for r in rows),
                       key=lambda x: -x["total"]["value"])
    else:
        items = []
    state = "live" if items else "empty"
    return envelope({"section": section, "date": day, "items": items}, None,
                    coverage=coverage(state, [], d0 if items else None, "Stored values as they were observed that day." if items else "No stored snapshot for this date."))


# ---------------- status ----------------
def status(db: Session, env: Optional[Dict[str, str]] = None) -> Dict:
    from app.providers.registry import get_provider
    names = [ig.PROVIDER_AUDIO, ig.PROVIDER_AUDIO_KABO, ig.PROVIDER_HASHTAG, ig.PROVIDER_HASHTAG_IGNIX]
    now, out = datetime.utcnow(), []
    for n in names:
        p = get_provider(n)
        if p is None:
            continue
        last = db.query(ProviderRun).filter(ProviderRun.provider == n).order_by(ProviderRun.started_at.desc()).first()
        ok = db.query(ProviderRun).filter(ProviderRun.provider == n, ProviderRun.status == "ok").order_by(ProviderRun.finished_at.desc()).first()
        st = p.status(env if env is not None else __import__("os").environ)
        out.append({"provider": n, "status": getattr(st, "value", str(st)), "interval_minutes": p.default_interval_minutes,
                    "last_run_status": last.status if last else None, "last_run_at": iso(last.started_at) if last else None,
                    "last_ok_at": iso(ok.finished_at) if ok and ok.finished_at else None,
                    "freshness": freshness(ok.finished_at if ok else None, p.default_interval_minutes, now),
                    "blocked_by": None if getattr(st, "value", str(st)) == "available" else "Flag off or credentials missing (see docs/instagram.md)."})
    return envelope({"providers": out, "unavailable": ig.UNAVAILABLE}, None)

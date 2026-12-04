"""Normalise audio signals from any source (Meta Audio API in U4, kabo.sh in U4b) into ig_audio / ig_audio_rank_obs.
Idempotent: re-running over the same signals inserts nothing new. The source column keeps sources apart."""
from __future__ import annotations

import re
from typing import Dict

from sqlalchemy.orm import Session

from app.core.instagram import PROVIDER_AUDIO, PROVIDER_AUDIO_KABO, SOURCE_KABO, SOURCE_META
from app.db.models import IgAudio, IgAudioRankObs, SignalRow

SOURCES = {PROVIDER_AUDIO: SOURCE_META, PROVIDER_AUDIO_KABO: SOURCE_KABO}


def _audio_key(row: SignalRow) -> str:
    extra = row.extra or {}
    if extra.get("ig_audio_id"):
        return str(extra["ig_audio_id"])
    return "name:" + re.sub(r"[^a-z0-9]+", "-", row.keyword.lower()).strip("-")[:90]


def sync_audio(db: Session) -> Dict[str, int]:
    made = {"audio": 0, "rank_obs": 0}
    rows = (db.query(SignalRow).filter(SignalRow.provider.in_(list(SOURCES)), SignalRow.metric_name == "audio_rank")
            .order_by(SignalRow.captured_at).all())
    cache: Dict[str, IgAudio] = {}
    for r in rows:
        key = _audio_key(r)
        a = cache.get(key) or db.query(IgAudio).filter(IgAudio.ig_audio_id == key).first()
        if a is None:
            extra = r.extra or {}
            title = r.keyword.split(" - ")[0] if extra.get("artist") else r.keyword
            a = IgAudio(ig_audio_id=key, title=title[:300], artist=(extra.get("artist") or None), audio_type="unknown"
                        if r.provider == PROVIDER_AUDIO_KABO else "music", topic_id=r.topic_id, first_seen_at=r.captured_at)
            db.add(a)
            db.flush()
            made["audio"] += 1
        cache[key] = a
        src = SOURCES[r.provider]
        exists = db.query(IgAudioRankObs.id).filter(IgAudioRankObs.audio_id == a.id, IgAudioRankObs.source == src,
                                                    IgAudioRankObs.observed_at == r.captured_at).first()
        if not exists:
            db.add(IgAudioRankObs(audio_id=a.id, audio_type=a.audio_type, rank=int(r.value or 0), observed_at=r.captured_at, source=src))
            made["rank_obs"] += 1
    db.commit()
    return made

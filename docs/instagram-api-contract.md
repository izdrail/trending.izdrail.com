
## Implementation notes (U7, additive only, no breaking change to the draft)
- Ranges: `24h|7d|30d|90d` (422 otherwise). No `from`/`to` yet.
- `/audio` items add `in_latest_list` (false when a sound dropped off the newest list; sorted after listed ones). `rank_movement` and the kabo estimate fields are `unavailable` with a reason when not backed by data. `/audio?sort=` is `rank|momentum|new`; `q` filters title/artist.
- `/hashtags`: `total` carries `rounded: true` and `as_of`; `weekly_growth` carries `delta`, `reliable`, `rounding_error`, `n` = weeks. `sort=emerging` lists only tags with reliable positive growth. `category_rank` is the position in the Ignix category list.
- `/overview` returns `{sections: {audio, hashtags, reels, topics}}`, each `{coverage, top: [<=3]}`.
- `/reels` and `/topics` return `items: []` plus coverage `needs_credentials` until Meta data exists (U5/U6 fill them).
- `/status` -> `{providers: [{provider, status, interval_minutes, last_run_status, last_run_at, last_ok_at, freshness, blocked_by}], unavailable: {...}}`.
- `/snapshots` supports `audio` and `hashtags` (latest observation of the day); `topics` returns an empty snapshot until U6.
- Not yet built: `/explanations` (U8).
- Reels (U5, built): `GET /reels?range&hashtag&sort=engagement|velocity&limit` -> items `{hashtag, polled_at, sample_size, reel_count, reel_share, likes_mean, comments_mean, engagement_mean, like_velocity, views, engagement_rate}`. Means are over Reels (VIDEO) in the newest poll per hashtag; posts that hide likes are excluded from the like mean (n shows how many counted). `like_velocity` = mean likes/hour over Reels seen in 2+ polls, else unavailable. `views` and `engagement_rate` are always unavailable. Aggregates only.
- Topics (U6, built): `GET /topics?range&sort=emerging|volume&limit&kind=keyword|hashtag` -> items `{term, kind, score, recent_count, baseline_mean, series (daily mean mentions), related_hashtags, explanation_id}`. Series are daily; `emerging` lists only terms passing the analytics guards (4 days of polls, 5 recent mentions, rising). Until then `items: []` with coverage `partial` and a note counting the days collected. `category` does not apply to topics.

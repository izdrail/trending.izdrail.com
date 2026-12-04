# Instagram API contract, v2 (U7 draft)

All routes: `GET /api/v2/instagram/...`, behind the same auth as the other v2 routes. Envelope is the existing `{"data": ..., "meta": {...}}`
(`meta` = range, generated_at, sources, plus the fields below). Read stored rows only. No endpoint calls Instagram or a third party.

## Shared rules
- Every number is an object `{"value": 123.0, "type": "measured|estimate|derived", "source": "meta|kabo|ignix", "n": <sample size or null>}`.
  Frontend must render the `type` badge. Never show a bare number.
- A metric we cannot provide is `{"value": null, "type": "unavailable", "reason": "<text from app/core/instagram.py UNAVAILABLE>"}`. Same shape, never omitted, never 0.
- `meta.coverage` per section: `{"state": "live|partial|empty|needs_credentials", "sources": [...], "last_observed_at": ISO|null, "note": str}`. Empty states are honest: no filler rows.
- Common query params: `range` (24h|7d|30d|90d), `category` (existing category slugs), `limit` (1..100), `q` (text filter), `sort`. `from`/`to` dates optional, as in /news.
- Time series: `points: [{"t": ISO, "value": number|null}]`, ascending. Gaps are null, not interpolated.
- Unknown category or range: 422. Unknown id: 404.

## Endpoints
1. `GET /instagram/overview` -> `{sections: {audio, reels, hashtags, topics}}`, each `{coverage, top: [3 items], headline}`. Feeds the dashboard cards.
2. `GET /instagram/audio?range&sort=rank|momentum|new&limit` -> items `{id, title, artist, audio_type, rank:{...measured, source}, rank_movement:{...derived}, reels_using:{estimate}, new_24h:{estimate}, top_reel_median_views:{estimate}, like_rate:{estimate}, explanation_id|null}`. Kabo supplies the top 5 full rows and 20 names, so most items carry rank only; other fields are `unavailable` with the reason. Source is always shown.
3. `GET /instagram/audio/{id}` -> item plus `series: {rank:[...], reels_using:[...]}` and `snapshots` (latest per day, up to the range). Drill-down.
4. `GET /instagram/hashtags?range&category&sort=total|growth|rank|emerging&limit` -> items `{hashtag, category, total:{estimate, source:ignix, rounded}, weekly_growth:{value (percent), type: derived, source, n (weeks), delta, reliable, rounding_error}|unavailable, category_rank:{measured}, size_bucket, sampled_posts_per_hour:{estimate}|unavailable}`. Growth needs 2 weeks of Ignix data, so it is `unavailable` ("needs two weekly snapshots") until then.
5. `GET /instagram/hashtags/{name}` -> item plus `series: {total:[...weekly], rank:[...]}`; with Meta data also `sample: {posts_per_hour, engagement_mean, video_share}` (all derived/estimate).
6. `GET /instagram/reels?range&hashtag&sort=engagement|velocity&limit` -> aggregates only, from sampled hashtag media (Meta, needs credentials): `{hashtag, sample_size:{measured}, reel_count:{measured}, reel_share:{derived}, likes_mean:{derived}, comments_mean:{derived}, engagement_mean:{derived}, like_velocity:{derived}|unavailable}`. `views` and `engagement_rate` are `unavailable` (no views/followers for public media). No post-level rows, no usernames. Until Meta data exists: `coverage.state = needs_credentials`, `items: []`.
7. `GET /instagram/topics?range&category&sort=emerging|volume&limit` -> items `{term, kind: keyword|hashtag, score:{derived, n}, recent_count:{derived}, baseline_mean:{derived}, series:[...], related_hashtags:[...], explanation_id|null}`. Uses `emerging_score` (None means not listed). Needs caption-term data from Meta, so `needs_credentials` until then.
8. `GET /instagram/snapshots?section=audio|hashtags|topics&date=YYYY-MM-DD` -> the stored ranked list as of that day (historical snapshot). `GET /instagram/snapshots/dates?section=` -> dates available.
9. `GET /instagram/explanations/{id}` and `POST /instagram/explanations` `{section, key}` -> `{text, grounded_on: [{metric, value, type, source}], model, generated_at, cached}`. Local Ollama only, grounded on stored metrics, must cite them; refuses with `state: insufficient_data` when the series is under the analytics guards. AI text is labelled `ai_generated`.
10. `GET /instagram/status` -> per provider: flag state, last run, last observed, and what is blocked and why (Meta credentials, off flags). Used for the empty-state copy.

## Dashboard mapping (U9)
Four sections (audio growth, reel engagement, hashtag growth, emerging topics), each with a time-series chart, category and range filters, a sortable list, and a drill-down panel from the `{id}` routes plus the explanation. Sections in `needs_credentials` or `empty` show the coverage note, not sample data.

## Not in this contract
Creator names, captions, post links, follower counts, views or reach for public posts. Ignix viral reels. Kabo locked rows.

## Implementation notes (U7, additive only, no breaking change to the draft)
- Ranges: `24h|7d|30d|90d` (422 otherwise). No `from`/`to` yet.
- `/audio` items add `in_latest_list` (false when a sound dropped off the newest list; sorted after listed ones). `rank_movement` and the kabo estimate fields are `unavailable` with a reason when not backed by data. `/audio?sort=` is `rank|momentum|new`; `q` filters title/artist.
- `/hashtags`: `total` carries `rounded: true` and `as_of`; `weekly_growth` carries `delta`, `reliable`, `rounding_error`, `n` = weeks. `sort=emerging` lists only tags with reliable positive growth. `category_rank` is the position in the Ignix category list.
- `/overview` returns `{sections: {audio, hashtags, reels, topics}}`, each `{coverage, top: [<=3]}`.
- `/reels` and `/topics` return `items: []` plus coverage `needs_credentials` until Meta data exists.
- `/status` -> `{providers: [{provider, status, interval_minutes, last_run_status, last_run_at, last_ok_at, freshness, blocked_by}], unavailable: {...}}`.
- `/snapshots` supports `audio` and `hashtags` (latest observation of the day); `topics` returns an empty snapshot until U6.
- Not yet built: `/explanations` (U8).
- Reels (U5, built): `GET /reels?range&hashtag&sort=engagement|velocity&limit` -> items `{hashtag, polled_at, sample_size, reel_count, reel_share, likes_mean, comments_mean, engagement_mean, like_velocity, views, engagement_rate}`. Means are over Reels (VIDEO) in the newest poll per hashtag; posts that hide likes are excluded from the like mean (n shows how many counted). `like_velocity` = mean likes/hour over Reels seen in 2+ polls, else unavailable. `views` and `engagement_rate` are always unavailable. Aggregates only.
- Topics (U6, built): `GET /topics?range&sort=emerging|volume&limit&kind=keyword|hashtag` -> items `{term, kind, score, recent_count, baseline_mean, series (daily mean mentions), related_hashtags, explanation_id}`. Series are daily; `emerging` lists only terms passing the analytics guards (4 days of polls, 5 recent mentions, rising). Until then `items: []` with coverage `partial` and a note counting the days collected. `category` does not apply to topics.
- Explanations (U8, built): `POST /explanations {section: audio|hashtags|topics, key, refresh?}` returns `{section, key, state: ok|insufficient_data, text, ai_generated, grounded_on:[{metric,value,type,source}], llm_status, model, generated_at, cached, id}` (`id` only when the text is a cached AI answer). `GET /explanations/{id}` reads a cached one. `key` = audio id or hashtag name. `insufficient_data` carries `reason` and never calls the model (audio needs 2 rank observations from one source, hashtags need 2 weekly snapshots, topics are always insufficient until U6). If the model is down or its answer contains a number not in the evidence, `text` is a deterministic summary of the stored metrics, `ai_generated` is false and `llm_status` says why. Explanations never state causes: the data holds no captions or creators.

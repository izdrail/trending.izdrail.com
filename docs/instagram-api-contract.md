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
4. `GET /instagram/hashtags?range&category&sort=total|growth|rank|emerging&limit` -> items `{hashtag, category, total:{estimate, source:ignix, rounded}, weekly_growth:{derived, pct, delta, reliable, rounding_error, weeks}|unavailable, category_rank:{measured}, size_bucket, sampled_posts_per_hour:{estimate}|unavailable}`. Growth needs 2 weeks of Ignix data, so it is `unavailable` ("needs two weekly snapshots") until then.
5. `GET /instagram/hashtags/{name}` -> item plus `series: {total:[...weekly], rank:[...]}`; with Meta data also `sample: {posts_per_hour, engagement_mean, video_share}` (all derived/estimate).
6. `GET /instagram/reels?range&hashtag&sort=engagement|velocity&limit` -> aggregates only, from sampled hashtag media (Meta, needs credentials): `{hashtag, sample_size:{measured}, likes_mean:{derived}, comments_mean:{derived}, engagement_mean:{derived}, video_share:{derived}, like_velocity:{derived}|unavailable}`. `views` and `engagement_rate` are `unavailable` (no views/followers for public media). No post-level rows, no usernames. Until Meta credentials exist: `coverage.state = needs_credentials`, `items: []`.
7. `GET /instagram/topics?range&category&sort=emerging|volume&limit` -> items `{term, kind: keyword|hashtag, score:{derived, n}, recent_count:{derived}, baseline_mean:{derived}, series:[...], related_hashtags:[...], explanation_id|null}`. Uses `emerging_score` (None means not listed). Needs caption-term data from Meta, so `needs_credentials` until then.
8. `GET /instagram/snapshots?section=audio|hashtags|topics&date=YYYY-MM-DD` -> the stored ranked list as of that day (historical snapshot). `GET /instagram/snapshots/dates?section=` -> dates available.
9. `GET /instagram/explanations/{id}` and `POST /instagram/explanations` `{section, key}` -> `{text, grounded_on: [{metric, value, type, source}], model, generated_at, cached}`. Local Ollama only, grounded on stored metrics, must cite them; refuses with `state: insufficient_data` when the series is under the analytics guards. AI text is labelled `ai_generated`.
10. `GET /instagram/status` -> per provider: flag state, last run, last observed, and what is blocked and why (Meta credentials, off flags). Used for the empty-state copy.

## Dashboard mapping (U9)
Four sections (audio growth, reel engagement, hashtag growth, emerging topics), each with a time-series chart, category and range filters, a sortable list, and a drill-down panel from the `{id}` routes plus the explanation. Sections in `needs_credentials` or `empty` show the coverage note, not sample data.

## Not in this contract
Creator names, captions, post links, follower counts, views or reach for public posts. Ignix viral reels. Kabo locked rows.

# Instagram trend intelligence

Status: foundation (U1). Tables, contract constants and provider skeletons exist; collectors, analytics, API and UI follow in U2 to U9.
Nothing here runs without a Meta app. Official Graph API only: no scraping, no paid third-party APIs.

## What is and is not available
| Dimension | Source | Label | Notes |
| --- | --- | --- | --- |
| Hashtag post frequency | `recent_media` (last 24h, 50 per page) | estimate (sampled) | A sample, never a total |
| Hashtag total posts / audience | none | unavailable | The hashtag node has only id and name |
| Likes, comments per sampled post | `recent_media`, `top_media` | measured (per post); means and shares over the sample are derived | `like_count` missing when the owner hides likes |
| Views, view growth, engagement rate | none for public media | unavailable | Insights cover owned accounts only |
| Trending audio list and rank history | Audio API `GET /ig_audio` | measured (rank) | Facebook Login only |
| Audio usage counts, Reels per audio | none documented | unavailable | Needs a live-account probe before any promise |
| Related hashtags, emerging terms | co-occurrence in sampled captions | derived | Caption text is not stored |
| Growth, acceleration, momentum | our snapshots | derived | Same maths as the rest of Trending |

Hard limit: 30 unique hashtags per rolling 7 days per IG user, and any `recent_media`/`top_media` call counts. The watchlist is therefore 30 hashtags, rotated slowly.

## Configuration (all unset by default)
`INSTAGRAM_ENABLED=true`, `IG_ACCESS_TOKEN` (long-lived user token, `instagram_basic`), `IG_USER_ID` (professional account linked to a Page). Needs a Meta app with Instagram Public Content Access (App Review, business verification). Secrets go in Coolify env only.

## Data model
`ig_hashtags`, `ig_media_obs`, `ig_audio`, `ig_audio_rank_obs`, `ig_terms` (see `app/db/models.py`). Time series use the existing `signals` and `snapshots` path with providers `instagram_hashtag` and `instagram_audio` and the metric names in `app/core/instagram.py`. No usernames and no caption text are stored.

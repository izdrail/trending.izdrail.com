# Instagram trend intelligence

Status (4 Dec 2026): audio (kabo), hashtag totals (ignix), analytics, `/api/v2/instagram`, AI explanations, the Meta hashtag collector, Reel engagement and emerging topics are on main. The dashboard is `/instagram` (U9). Meta-sourced data (Reel engagement, emerging topics, hashtag post rate) is built on documented API shapes and fixtures and has never run against live Instagram; those sections show `needs_credentials` until it does.
Sources: Meta's official Graph API (needs a Meta app) and two third-party public pages (kabo.sh, ignix.social). The ignix terms forbid scraping and Stefan overrode that on 4 Dec 2026 (see below). Nothing else is scraped. No paid APIs. Contract: `docs/instagram-api-contract.md`.

## Environment variables
| Name | Default | Needed for |
| --- | --- | --- |
| `INSTAGRAM_AUDIO_KABO_ENABLED` | off | kabo.sh audio collector (1/true/yes/on). Every 12h. |
| `INSTAGRAM_HASHTAG_IGNIX_ENABLED` | off | ignix.social hashtag collector (1/true/yes/on). Weekly. |
| `INSTAGRAM_ENABLED` | off | Master flag for the two Meta providers (also needs the token and user id) |
| `IG_ACCESS_TOKEN` | unset | Meta long-lived token. Secret. Never in a URL. |
| `IG_USER_ID` | unset | Meta professional account id |
| `IG_WATCHLIST` | empty | Comma separated hashtags to sample (max 30, Meta's limit). The Meta hashtag poll fails without it. |
| `IG_GRAPH_VERSION` | v25.0 | Optional. v21.0 expires 21 Jan 2027, v25.0 expires 29 Jul 2028 (Meta's versions table). |
| `AI_BASE_URL`, `AI_MODEL` | existing defaults | Explanations use the same local Ollama as the other AI features |
| `PROVIDERS_DISABLED`, `PROVIDER_<NAME>_ENABLED` | none | Existing kill switches (comma list of provider names, or one flag per provider set to false). |
`INSTAGRAM_ENABLED` plus the token and user id is enough to make the Meta hashtag provider available. With an empty `IG_WATCHLIST` it still runs every 2 hours and fails each time (recorded in provider runs), so set `IG_WATCHLIST` before the three others. Any provider can be switched off without code with `PROVIDER_<NAME>_ENABLED=false` (for example `PROVIDER_INSTAGRAM_HASHTAG_ENABLED=false`) or by listing it in `PROVIDERS_DISABLED`. Kabo and ignix need only their own flag. Secrets go in Coolify env only. No schema change after migration v2.

## What is and is not available
| Dimension | Source | Label | Notes |
| --- | --- | --- | --- |
| Hashtag post frequency | `recent_media` (last 24h, 50 per page) | estimate (sampled) | A sample, never a total |
| Hashtag total posts | Meta: none. ignix.social weekly page | estimate (third party, rounded) | Meta's hashtag node has only id and name. Weekly growth is derived and needs two weeks |
| Likes, comments per sampled post | `recent_media`, `top_media` | measured (per post); means and shares over the sample are derived | `like_count` missing when the owner hides likes |
| Views, view growth, engagement rate | none for public media | unavailable | Insights cover owned accounts only |
| Trending audio list and rank history | kabo.sh (live), Meta Audio API `GET /ig_audio` (not built) | measured (rank, third-party ordering) | Reels-using and growth only for the top 5, as estimates |
| Audio usage counts, Reels per audio | none documented | unavailable | Needs a live-account probe before any promise |
| Related hashtags, emerging terms | co-occurrence in sampled captions | derived | Caption text is not stored |
| Growth, acceleration, momentum | our snapshots | derived | Same maths as the rest of Trending |

Hard limit: 30 unique hashtags per rolling 7 days per IG user, and any `recent_media`/`top_media` call counts. The watchlist is therefore 30 hashtags, rotated slowly.

## Meta prerequisites
`IG_ACCESS_TOKEN` is a long-lived user token (`instagram_basic`) and `IG_USER_ID` a professional account linked to a Page. Needs a Meta app with Instagram Public Content Access (App Review, business verification).

## Data model
`ig_hashtags`, `ig_media_obs`, `ig_audio`, `ig_audio_rank_obs`, `ig_terms` (see `app/db/models.py`). Time series use the existing `signals` and `snapshots` path with providers `instagram_hashtag` and `instagram_audio` and the metric names in `app/core/instagram.py`. No usernames and no caption text are stored.

## Audio source: kabo.sh (U4b, `instagram_audio_kabo`)
A third party's observed sample of Instagram's public Reels audio pages, not Instagram's chart and not data we measured.
Page: https://kabo.sh/tools/trending-instagram-audio (server-rendered; robots.txt allows it; no scraping clause in https://kabo.sh/terms as of 4 Dec 2026; operator DEALISM PTE. LTD.).
- Cadence: one request per run, every 12 hours, preceded by a robots.txt read (fail closed). The page refreshes about daily; the snapshot time on the page is the `captured_at`, so re-reading the same snapshot inserts nothing. Snapshots older than 72h are refused.
- Stored: ranks 1 to 20 (names, artists, audio ids from the page's JSON-LD) as `audio_rank` (measured, their ordering); for the open rows 1 to 5 only: `audio_reels_using`, `audio_new_24h`, `audio_top_reel_median_views`, `audio_top_reel_like_rate`, all `estimate`.
- Never done: rows 6+ show counts with the sound name behind a sign-in. They are not parsed and never matched to names. Cover art (Instagram CDN) is not fetched or stored.
- Off by default: set `INSTAGRAM_AUDIO_KABO_ENABLED=1` to run it.
- `ig_audio_rank_obs.source` (`meta` | `kabo`) keeps sources apart; `app/services/instagram_audio.py` normalises both into `ig_audio` / `ig_audio_rank_obs`.

## Migrations
Migration v2 creates the ig_* tables with `create_all`, which never alters an existing table. The final shape (including `ig_audio_rank_obs.source`) shipped in one deploy of #45 and #49 together. Any later column change needs a real ALTER migration (v3).

## Hashtag totals: ignix.social (U3b, `instagram_hashtag_ignix`)
Third-party weekly sample (https://ignix.social/trends/hashtags/instagram and 13 category pages). The site updates every Monday.
**Terms override.** Ignix's Terms and Acceptable Use forbid scraping, crawling and bots. robots.txt allows /trends. Stefan Bogdanescu chose to scrape it anyway (WhatsApp, 4 Dec 2026 06:09 GMT: "Override and scrape it anyway (your risk call)"). It is his explicit decision; keep the footprint small.
- Cadence: weekly (10080 min), about 14 requests (robots.txt, index, 13 categories), 2s apart, URL-only User-Agent, stop on 403/429. Off by default: `INSTAGRAM_HASHTAG_IGNIX_ENABLED=1`.
- Stored: hashtag, rounded public post total (`hashtag_posts_total`, estimate), category position (`hashtag_rank_<category>`, measured ordering), size bucket in extra. Week date = the page's "Updated" Monday.
- Never stored or parsed: the viral-reels section (creator usernames, followers, captions, thumbnails, links).
- Growth is not published. `app/services/instagram_hashtags.py` derives weekly growth from successive stored totals (derived; needs two weeks; totals are rounded so each row carries `rounding_error` and `reliable`). The weekly archive pages hold no counts, so there is no backfill.
- Evergreen totals are excluded from the general Trending ranking (`SERIES_ONLY_PROVIDERS`), so #fitness-type hashtags never crowd it.

## Analytics (U2, `app/services/instagram_analytics.py`)
Pure functions over (time, value) series, all labelled derived: `growth` (delta, pct, per hour; pct is None below a base of 1), `acceleration` (needs 3 points), `zscore` (needs 5 points and a non-flat history), `momentum` (needs 2 windows), `rank_movement`, `emerging_score` (Poisson-style lift, needs 4 points and 5 recent mentions). Each returns None, never 0, when the data cannot support a number, and reports `n`.
Guards: NaN/inf and None are dropped; naive and aware timestamps are normalised to UTC; rates need a gap of at least 15 minutes; z-score returns None for a flat history (relative epsilon); `emerging_score` returns None for flat or falling series and assumes evenly spaced buckets (halves are by point count, spacing is not normalised).

## Meta hashtag collector (U3, `instagram_hashtag`)
Official Graph API only. Built against the documented response shapes with a fixture (tests/fixtures/ig_hashtag_recent_media.json); **not yet run against live Instagram** (no credentials). Setting the credentials is the only change needed to turn it on, but expect to verify field names, the Graph version and permissions on the first live run.
- Env: `INSTAGRAM_ENABLED=1`, `IG_ACCESS_TOKEN`, `IG_USER_ID`, `IG_WATCHLIST` (comma separated hashtags, capped at 30 unique per 7 days, Meta's limit), optional `IG_GRAPH_VERSION` (default v25.0, see Meta's versions table).
- Per hashtag per poll (every 2h): `ig_hashtag_search`, then `recent_media` for up to 2 pages of 50. The token goes in an `Authorization: Bearer` header only. Meta's `paging.next` URLs carry the token, so they are never followed: the `after` cursor is used instead.
- Signals: `sample_size` (measured), `posts_per_hour_sampled` (estimate, a lower bound when the 2-page cap cut the sample, `extra.lower_bound`), `video_share_sampled`, `likes_mean_sampled`, `comments_mean_sampled`, `engagement_mean_sampled` (derived, with `n`). Posts that hide likes are left out of the like mean and stored with NULL likes.
- Captions are read inside the collector only to count keywords and co-occurring hashtags (a term needs 2 mentions); @handles, URLs and emails are stripped first, and only the counts are kept. Posts without an id or a parseable timestamp are dropped. Retries are off for the run (a 429 costs one request). No usernames exist in this API, no views, no reach.
- `app/services/instagram_media.py` `sync_media` (called by the scheduler after the run) writes `ig_hashtags`, `ig_media_obs`, `ig_terms` idempotently.
- Stops on 400/401/403/429 so a bad token or rate limit does not spend the hashtag budget.

## API, explanations, dashboard
- `GET /api/v2/instagram/{status,overview,audio,audio/{id},hashtags,hashtags/{name},reels,topics,snapshots,snapshots/dates}` and `POST /explanations`, `GET /explanations/{id}`. Every number is `{value, type, source, n}` or `{value: null, type: "unavailable", reason}`. See the contract for shapes.
- Explanations use local Ollama only, are grounded on stored metrics (label and source on every evidence line), refuse without calling the model when under the analytics guards, never state causes, and fall back to a deterministic summary (`ai_generated: false`) if the model is down or invents a figure.
- Historical snapshots are the stored observations per day (`/snapshots`); signals are kept 120 days by default (`RETENTION_SIGNALS_DAYS`).
- Reels and topics return `needs_credentials` until the Meta collector has data. Topics need 4 days of polls before any score.

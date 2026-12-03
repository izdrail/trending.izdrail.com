# Community, social and question providers (lane C)

| Provider | Source | Metric (type) | Interval | Notes |
| --- | --- | --- | --- | --- |
| wikipedia | Wikimedia REST pageviews (top articles, per-article daily) | pageviews (measured) | 6h | Identified User-Agent. Top list is 2 days old (publication lag). |
| hackernews | Algolia HN API, front page | points (measured) | 30m | Link + discussion URL in `extra`. |
| stackexchange | API 2.3 `questions?sort=hot`, no key | score (measured) | 2h | stackoverflow, superuser, serverfault. 300 req/day/IP limit; we use ~3 per run. |
| lobsters | `hottest.json` | score (measured) | 1h | |
| devto | `dev.to/api/articles` top (1d) + rising | reactions (measured) | 1h | no key; title, counts, tags, link only |
| producthunt | Atom feed | launches (measured, count of 1) | 3h | Feed has no votes, so no popularity score is claimed. |
| mastodon | mastodon.social `/api/v1/trends/tags` | uses/day (measured) | 2h | Instance-wide, not network-wide. |
| bluesky | public AppView `getTrendingTopics` | rank (measured, lower is better) | 2h | No volume published. |
| reddit | App-only OAuth listing (oauth.reddit.com) when `REDDIT_CLIENT_ID` + `REDDIT_CLIENT_SECRET` are set, else unauthenticated JSON then RSS (r/popular + 5 subs) | rank (measured, lower is better) | 2h | Link + title + subreddit only. RSS has no score, so we store position, never post content. Reddit returns 429 to some datacenter IPs; the provider keeps partial data and the scheduler backs off. |
| autocomplete | Google + YouTube suggest with question prefixes | questions | 12h | Needs tracked keywords (`ctx.keywords`) or an on-demand `search()`. |
| youtube | YouTube Data API v3 `videos.list chart=mostPopular` | views, likes | 6h | Needs `YOUTUBE_API_KEY`; status `unavailable` until set. 1 quota unit per call. |
| youtube_rss | Channel Atom feeds | videos (no stats) | 6h | Set `YOUTUBE_CHANNEL_IDS=UC...,UC...`. Keyless fallback. |

## Read API (`app/api/routers/social.py`)
`GET /api/v2/social?platform=&geo=&range=&limit=`, `GET /api/v2/questions?q=&limit=`, `GET /api/v2/videos?q=&geo=&category=&limit=`.
All read stored rows only. Empty list plus `meta.sources` (status + freshness) when nothing is collected yet.

## Getting the YouTube key (needs Stefan's Google account)
Google Cloud console > new project > APIs & Services > enable "YouTube Data API v3" > Credentials > Create API key > restrict it to that API. Put it in the Coolify app env as `YOUTUBE_API_KEY`.

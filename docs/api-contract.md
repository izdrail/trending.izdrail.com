# Trends Intelligence Platform: contract (frozen by lane A)

Lanes B-E code against this file. Lane A owns it. Change requests go through lane A (an issue, label `contract`).
Existing `/api/v1/*` endpoints (Google Trends wrapper) stay unchanged. New product API is `/api/v2/*`.

## 1. Provider contract (`app/providers/`)
- `dto.py`: `Signal`, `Article`, `Question`, `Video`, `CollectionResult`, `MetricType`.
- `base.py`: `Provider` ABC, `Capabilities`, `CollectContext`, `ProviderStatus`.
- `registry.py`: `@register` decorator, `discover()` imports every module in `app/providers/impl/`.
- `http.py`: `HttpClient` (identified User-Agent, timeout, retry with backoff on 429/5xx, per-host spacing).

A provider is ONE file in `app/providers/impl/<name>.py`:

```python
from datetime import datetime
from app.providers.base import Provider, Capabilities, CollectContext
from app.providers.dto import CollectionResult, Signal, MetricType
from app.providers.registry import register

@register
class WikipediaProvider(Provider):
    name = "wikipedia"
    display_name = "Wikipedia"
    capabilities = Capabilities(trending=True, interest_history=True)
    default_interval_minutes = 360
    required_env = ()            # e.g. ("YOUTUBE_API_KEY",) => status "unavailable" until set
    terms_note = "Wikimedia APIs: identified User-Agent required."
    # blocker = "No public API"  => status "blocked", never scheduled

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        data = await ctx.http.get_json("https://...")
        return CollectionResult(signals=[Signal(provider=self.name, keyword="...", metric_name="pageviews",
                                metric_type=MetricType.MEASURED, value=123, captured_at=datetime.utcnow(),
                                geo=None, category="technology", source_url="https://...")])
```

Rules for providers:
1. No DB access, no globals, no file writes. Use `ctx.http` only. Return DTOs.
2. Raise on failure. The scheduler records it in `provider_runs`, backs off (x2 per failure, max x8), and keeps going.
3. `metric_type`: `measured` (real platform metric), `index` (source relative index, e.g. Google 0-100), `estimate` (bucketed, e.g. "500+"), `derived` (computed by us, lane A only).
4. `captured_at` is UTC, the time the value applies to (not fetch time). Dedupe key is provider+normalised keyword+geo+metric_name+captured_at, so re-fetching the same data is safe.
5. Articles: link, title, publisher name for attribution, short snippet only. No full article bodies.
6. `category` is a slug from `app/core/categories.py` or None. `geo` is ISO-3166 alpha-2 or None (worldwide).
7. Set `required_env` for any key. Missing key means status `unavailable`, never a crash.
8. Per-provider enable switch: `PROVIDER_<NAME>_ENABLED=false` or `PROVIDERS_DISABLED=a,b`.
9. Tests: one test file per provider using `httpx.MockTransport` fixtures (see `tests/test_http_client.py`). No live network in tests.

## 2. Database (lane A, `app/db/models.py`, migrations in `app/db/migrations.py`)
`topics`, `topic_aliases`, `signals`, `snapshots` (hour/day rollups), `articles`, `questions`, `videos`, `provider_runs`, `ai_insights`.
New migration = append `(version, fn)` to `MIGRATIONS`. Never edit an applied one. Lanes needing schema changes ask lane A.
Read access for lanes: `app/db/session.py: get_db`, models. Writes only through `app/db/repository.py: save_result` (providers) or the service owning the table.

## 3. Response envelope for all `/api/v2` endpoints
```json
{
  "data": { },
  "meta": {
    "geo": "US", "range": "7d", "category": "technology",
    "generated_at": "2026-12-03T13:30:00Z",
    "sources": [ {"provider": "wikipedia", "metric_type": "measured", "last_ok_at": "2026-12-03T12:00:00Z", "freshness": "fresh"} ]
  }
}
```
`freshness`: `fresh | stale | very_stale | never`. Empty result = `data` empty list plus `meta.sources` explaining which providers have no data (UI uses this for empty states).
Query params shared by all list endpoints: `geo` (ISO alpha-2 or `WW`), `category` (slug), `range` (`24h|7d|30d|90d|12m`) or `from`/`to` (ISO dates), `limit` (default 20, max 100), `q` where relevant.

## 4. `/api/v2` endpoints (owner lane in brackets)
Providers (A, exists now): `GET /api/v1/providers` -> status, capabilities, blocker, terms_note, last_ok_at, freshness, consecutive_failures.
- `GET /api/v2/categories`, `GET /api/v2/geos` [A]
- `GET /api/v2/trending` -> items `{topic, slug, score, growth_pct, rank, providers[], category, geo}` [A, T23]
- `GET /api/v2/rising` and `GET /api/v2/declining` -> same item shape plus `momentum`, `anomaly` [A, T23]
- `GET /api/v2/keyword/{kw}` -> `{topic, summary_stats, related[], rising_queries[], geo_breakdown[], providers[]}` [A aggregates; lanes add their parts via services]
- `GET /api/v2/keyword/{kw}/history?range=` -> `{series:[{provider, metric_name, metric_type, points:[[ts, value]]}]}` [A]
- `GET /api/v2/compare?keywords=a,b,c&range=` -> `{series:[{keyword, points}]}` normalised 0-100 per provider [A]
- `GET /api/v2/news?q=&category=&geo=&lang=&from=&to=&sort=latest|trending` -> articles `{id,title,url,source,published_at,keyword,cluster_key}`; `GET /api/v2/news/volume?q=&range=`; `GET /api/v2/news/{id}/related` [B]
- `GET /api/v2/questions?q=&limit=` [C]
- `GET /api/v2/social?platform=&geo=` -> trending items from hn, mastodon, bluesky, reddit, youtube, producthunt, lobsters [C]
- `GET /api/v2/videos?q=&geo=&category=` [C]
- `POST /api/v2/ai/analyze {keyword}`, `POST /api/v2/ai/content {keyword, kind}`, `POST /api/v2/ai/chat {message, history[]}`, `GET /api/v2/ai/discovery` [E]. Every AI answer returns `sources: [{type, id, url}]`; no source rows = answer says there is no data.
Controllers contain no external HTTP calls; they read stored rows through services.

## 5. File ownership (no overlapping edits)
| Lane | Owns |
| --- | --- |
| A Backend core | `app/core/`, `app/db/`, `app/jobs/`, `app/services/{topics,scoring,keyword}.py`, `app/api/routers/{providers,trends_v2,keyword}.py`, `docs/`, `Dockerfile`, CI |
| B News + Google | `app/providers/impl/{google_trends,google_news,gdelt}*.py`, `app/services/news.py`, `app/api/routers/news.py`, their tests |
| C Community/social | `app/providers/impl/*` for all other providers, `app/api/routers/{social,questions,videos}.py`, their tests |
| D Frontend | `web/` only |
| E AI | `app/ai/`, `app/api/routers/ai.py`, their tests |
| F QA | `tests/e2e/`, reviews and issues; no feature files |
Legacy routers in `app/api/routers/{system,trends,trending,meta,exports,comparisons,admin}.py` are frozen (lane A only).
Register a new router in `app/factory.py` (one-line change; lane A merges, or the lane adds its line only).

## 6. Process rules (from Stefan)
Work on main, logical commits, `Fixes #N`, tests green before push, no branches/PR stacks, no tags, no paid APIs, no invented data in UI (empty states instead), real screenshots for UI work, deploy to Coolify only when green and verified.
Decisions: Reddit = link + title + score via RSS only. YouTube via free API key in Coolify env. Vue 3 frontend, the old UI was removed (Stefan, 13:44); the SPA is the only UI. AI = Ollama at ai.izdrail.com only.

## 7. Implemented by lane A (T23), live now
`GET /api/v2/{categories,geos,trending,rising,declining,compare}`, `GET /api/v2/keyword/{kw}`, `GET /api/v2/keyword/{kw}/history`.
- Reads hour (range 24h) or day (7d..12m) snapshots, written by `app/services/rollup.py` after every collection run (idempotent, covers backfilled history because it follows `fetched_at`).
- Per topic series = mean over (provider, metric, geo) series each scaled to its own peak in the window, so providers are comparable. `score` 0-100, `growth_pct`, `momentum`, `zscore`, `anomaly` are all `metric_type: derived`. `growth_pct` is null (not infinite) when the baseline is zero or data is too short.
- `geo` omitted or `WW` = all geos combined; `XX` = only rows stored with that geo. Providers should store `geo=None` for worldwide-only sources.
- `keyword/{kw}` accepts the display name or slug (normalised). Unknown keyword returns 200 with `meta.known=false` and empty data (UI empty state), not 404.
- `meta.sources[]` lists only AVAILABLE providers with `last_ok_at` and `freshness`.
- Interest-history providers (e.g. Wikipedia, Google interest_over_time) should emit one Signal per day with `captured_at` at that day (backfill is fine; dedupe makes re-runs safe).

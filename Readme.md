# trending.izdrail.com

AI-powered Trends Intelligence & Discovery Platform (work in progress). FastAPI backend (`app/`), scheduled data collection from pluggable providers into SQLite, Vue 3 frontend (`web/`), local AI via Ollama.

- Contract for contributors and lanes: [docs/api-contract.md](docs/api-contract.md)
- Existing Google Trends wrapper API (`/api/v1/*`) is unchanged.

## Run

```bash
pip install -r requirements-dev.txt
python -m pytest -q
SCHEDULER_ENABLED=false uvicorn main:app --port 1099      # API + /docs
docker build -t izdrail/trending.izdrail.com . && docker run -p 1099:1099 -v trending-data:/data izdrail/trending.izdrail.com
```

## Configuration (env)

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./trends.db` (`/data/trends.db` in Docker) | History database. Mount `/data` as a persistent volume |
| `SCHEDULER_ENABLED` | `true` | Run the in-process collection scheduler |
| `SCHEDULER_TICK_SECONDS` | `30` | How often due providers are checked |
| `COLLECT_GEOS` | `US,GB` | Countries providers collect for |
| `ADMIN_API_KEY` | unset | Required for `DELETE /api/v1/cache` and `POST /api/v1/providers/{name}/run`; endpoints refuse when unset |
| `PROVIDER_<NAME>_ENABLED` / `PROVIDERS_DISABLED` | enabled | Turn providers off |
| `HTTP_USER_AGENT` | identifies trending.izdrail.com | User-Agent sent to data sources |
| `AUTH_USERNAME` / `AUTH_PASSWORD` | unset (login off, warning logged) | Login screen + session cookie for the whole app. Set both in the Coolify env, never in the repo. Only one set = app locked. Optional `AUTH_SECRET` (cookie signing key), `AUTH_SESSION_HOURS` (default 168). Changing the password signs everyone out. `/healthz` stays open. |
| provider keys | unset | e.g. `YOUTUBE_API_KEY`; a provider without its key shows as `unavailable` |
| `TRENDING_SCRAPE_PROXY`, `REDDIT_PROXY`, `GOOGLE_TRENDS_INTEREST_PROXY` | unset | optional egress proxy (`http://user:pass@host:port`) used only by the reddit and google_trends_interest providers; unset means direct |
| `TRACKED_KEYWORDS` | unset | comma separated seeds for keyword providers |

## API examples

```bash
# Which sources are configured, fresh, failing or blocked
curl -s https://trending.izdrail.com/api/v1/providers | jq '.providers[] | {name,status,freshness,blocker}'

# Health
curl -s https://trending.izdrail.com/healthz

# Trending, rising and declining topics (range 24h|7d|30d|90d|12m, optional geo and category)
curl -s 'https://trending.izdrail.com/api/v2/trending?range=7d&geo=US&category=technology&limit=10'
curl -s 'https://trending.izdrail.com/api/v2/rising?range=7d'
curl -s 'https://trending.izdrail.com/api/v2/declining?range=30d'

# One keyword: summary and history, compare 2-5 keywords
curl -s 'https://trending.izdrail.com/api/v2/keyword/laravel'
curl -s 'https://trending.izdrail.com/api/v2/keyword/laravel/history?range=30d'
curl -s 'https://trending.izdrail.com/api/v2/compare?keywords=laravel,symfony&range=90d'

# Categories and geos that have data
curl -s https://trending.izdrail.com/api/v2/categories
curl -s https://trending.izdrail.com/api/v2/geos

# Run one provider now (admin)
curl -s -X POST -H "X-API-Key: $ADMIN_API_KEY" https://trending.izdrail.com/api/v1/providers/wikipedia/run
```

Every `/api/v2` response is `{ "data": ..., "meta": { "sources": [...freshness...], "generated_at": ... } }`. Numbers that we compute (score, growth, momentum, anomaly) are labelled `derived`; platform numbers are `measured`, source indexes are `index`, bucketed figures are `estimate`.

Legacy Google Trends wrapper examples: `GET /api/v1/trending_now_by_rss?geo=US`, `GET /api/v1/categories`, `POST /api/v1/interest_over_time` (see `/docs`).

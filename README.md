
## Trading (paper only)

Merged from wsb-trader (#90). Alpaca PAPER account. One manual paper-order endpoint (small capped market buys, one per click); everything else is read-only. The auto-trade loop is OFF.
Env: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` (paper keys), optional `AUTO_TRADE_LOOP` (leave off). The UI is at `/trading`.

```bash
curl -b trending_session=... https://trending.izdrail.com/api/v2/trading/status
curl ... '/api/v2/trading/bars?symbol=SPY&range=1M'     # 1D 1W 1M 1Y 5Y, with SMA/RSI
curl ... /api/v2/trading/signals                         # attention signals, not advice
curl ... /api/v2/trading/mentions/history?symbol=NVDA
curl -X POST ... /api/v2/trading/ai                      # starts the text-only AI desk; GET same path for the result
python -m app.trading.import_history /path/to/market-history.sqlite   # idempotent import of wsb-trader history
```

## Session cookie transport

Keep `AUTH_COOKIE_SECURE=true` for HTTPS deployments, including TLS-terminating proxies.
The image sets it by default; the local development Compose file overrides it for plain HTTP.
When not forced on, the app uses the ASGI request scheme instead of reading raw proxy headers.
Leave existing login credentials and signing settings in place. Verify a fresh production HTTPS
login and logout each set `Secure`, `HttpOnly`, `SameSite=Lax` and `Path=/`. Existing browser
cookies are not changed until refreshed by signing in again.

## Optional Shorts runtime credential file

Keep Shorts Studio disabled until the existing private data volume is verified to belong to this
production application only, with no preview or other workload access, and the credential
subdirectory is excluded from volume backups, archives and support exports. Existing `/data`
SQLite backups can continue without copying this subdirectory. Do not use this method if the
storage or backup audience cannot be verified. This does not make the existing data mount read-only.

Set `SHORTS_API_TOKEN_FILE=/data/.shorts-integration/token` as a nonsecret runtime setting.
The app user must own `/data` (not group/other writable), `.shorts-integration` (owner-only),
and the regular token file (`0400` or `0600`, no extra hard links). Use exactly 64 lowercase hex
characters, optionally followed by one newline. No links or alternative file locations are accepted.
Do not set `SHORTS_API_TOKEN` at the same time. The normal `SHORTS_STUDIO_ENABLED` opt-in and
session requirement remain; the file is not read when Shorts Studio is off. Missing, invalid or
conflicting configuration keeps Shorts Studio unavailable without stopping Trending or printing a
credential. Stop or restart the service to remove or rotate a loaded bearer; changing the file on
disk alone does not change a running process. Never copy its bytes into an image, env value or log.

## Shorts Studio (`/shorts`)

Turns trending news into vertical shorts. The Shorts app (shorts.izdrail.com) stays the single
generation engine; Trending orchestrates it over its integration API and keeps the news linkage
in `shorts_projects` (migrations v9 and v10). Enable only for a single trusted admin workspace:
set `AUTH_USERNAME`, `AUTH_PASSWORD`, `SHORTS_STUDIO_ENABLED=true`, and `SHORTS_API_TOKEN` to
the dedicated server-to-server bearer. Keep it out of browser code. Production is pinned to
`https://shorts.izdrail.com`; there is no HTTP environment override. Restrict deployment egress to
the approved Shorts origin as part of release. `SHORTS_SYNC_ENABLED`
(default true) allows status/receipt readback but never resubmits unconfirmed creation on its own.
A pending project can be reopened and retried with its original operation key. Browser preview and
export are authenticated, streamed from the same completed output version, and limited to 256 MiB.
Only a confirmed upstream removal marks a linked row Removed; no replacement is created automatically.

The full workspace requires the matching managed Shorts engine for persisted chat history,
expanded draft controls and capacity-held same-scene retry. A verified older editorial v3 peer
still accepts draft instructions, but Trending labels chat history as unavailable. Authentication,
network and project lookup errors do not enable that send-only mode. With an older peer the
legacy illustration regeneration and review rules still apply.

```bash
# Create a Short from a stored news article (and a batch variant)
curl -b trending_session=... -X POST .../api/v2/shorts/from-news \
  -H 'content-type: application/json' -d '{"article_id": 123, "auto_render": false, "visual_source": "ai"}'
curl -b trending_session=... -X POST .../api/v2/shorts/from-news/batch \
  -H 'content-type: application/json' -d '{"article_ids": [123, 124, 125]}'
# Manual short from a pasted script or instruction
curl -b trending_session=... -X POST .../api/v2/shorts \
  -H 'content-type: application/json' -d '{"text": "A script about...", "mode": "script"}'
# List / detail (detail live-syncs the remote state: stages, script, scenes, outputs)
curl -b trending_session=... .../api/v2/shorts
curl -b trending_session=... .../api/v2/shorts/1
# Natural-language edit, render, retry, cancel
curl -b trending_session=... -X POST .../api/v2/shorts/1/messages \
  -H 'content-type: application/json' -d '{"text": "make it shorter"}'
curl -b trending_session=... -X POST .../api/v2/shorts/1/render -H 'content-type: application/json' -d "{\"quality\":\"standard\",\"draft_revision\":\"$DRAFT_REVISION\"}"
curl -b trending_session=... -X POST .../api/v2/shorts/1/retry
curl -b trending_session=... -X POST .../api/v2/shorts/1/cancel
# Assets: use links returned by project detail, all pinned to its output version
curl -b trending_session=... ".../api/v2/shorts/1/video?version=$VERSION"
curl -b trending_session=... ".../api/v2/shorts/1/thumbnail?version=$VERSION"
curl -b trending_session=... -OJ ".../api/v2/shorts/1/export?version=$VERSION"
```

The integration intentionally leaves stock/publisher media, shared library uploads, and cloned
voices to the separate Shorts admin application. News auto-render is unavailable while image review
is required. The
normal UI prepares a draft and allows script and scene editing. A news draft needs explicit human
review of the current scene images before Generate Video accepts the reviewed revision. Review the news
script for factual accuracy and inspect the generated editorial imagery before using an export.


Release checks still required: run the exact paired release on isolated generation infrastructure
and inspect every scene and the exported MP4, verify deployed egress and rollback, and check the
legacy admin regressions on the deployment image. Trending intentionally does not expose the
legacy asset/music libraries, custom voice cloning, a full structured scene editor, advanced
preferences and model controls, or publishing. This is the single-admin release line, not a
multi-tenant entitlement boundary. Keep the feature off during an upgrade or rollback until both
services support protocol v3 (including editorial review).


A generated scene's highlighted subject is a source-matching hint, not evidence about the pixels.
Use its project-only image preview to check the subject and lettering. Flagging does not regenerate
or edit the asset. Each acceptance is bound to the image and reviewed draft. Existing rendered
versions remain available where they were already retained.

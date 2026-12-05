# Reddit provider: blocked upstream (#84)

Status as of 2026-12-05: the `reddit` provider fails its runs with HTTP 403 from
`oauth.reddit.com` / `old.reddit.com`. Reddit blocks most datacenter IPs, and the
host that runs trending.izdrail.com is one of them.

## What is in place

- The provider already stops at the first 403/429 instead of hammering sibling
  endpoints, and the run is recorded as failed with the reason.
- `/api/v1/providers` now surfaces this as `runtime_blocked: true` with a `blocker`
  message naming the failure and the way out, once a provider's recent runs all
  fail with a block/rate-limit error. The providers/status UI reads the same fields.
- The optional egress proxy is the supported workaround: set `REDDIT_PROXY` (or the
  shared `TRENDING_SCRAPE_PROXY`) and only this provider's traffic goes through it.
  No credentials, no scraping trickery, nothing that violates Reddit's terms:
  app-only OAuth when `REDDIT_CLIENT_ID`/`REDDIT_CLIENT_SECRET` are set, otherwise
  the unauthenticated JSON/RSS listings, titles and scores only.

## What was deliberately not done

- No user-agent spoofing rotation, no cookie juggling, no residential proxy default.
  Until a proxy is configured the provider stays down and says so, rather than
  pretending to be a browser.

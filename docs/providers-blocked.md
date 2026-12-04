# Blocked platforms (documented stubs)

These register as providers with status `blocked`; they never run and show up in `/api/v1/providers` with the reason.
Code: `app/providers/impl/blocked_platforms.py`. No scraping, no paid APIs without explicit approval.

| Platform | Why blocked | What would unblock it |
| --- | --- | --- |
| X (Twitter) | API is pay-per-request only, no free read tier | Budget approval for a paid tier |
| TikTok | Research API is academic-only; Creative Center has no API and scraping breaks its terms | Academic access (not available) |
| Facebook | No public trends API; Content Library is for vetted researchers | Researcher approval |
| Threads | API covers your own account only | None realistic |
| LinkedIn | No public trends/news API; scraping forbidden | Partner programme |
| Pinterest | Trends API requires an approved business partner app | Partner approval |
| Quora | No public API; scraping forbidden | None |
| Bing | Bing Search APIs retired in 2025, no trend data replacement | None |

Instagram is no longer a blocked stub: see docs/instagram.md (it needs a Meta app with Instagram Public Content Access).

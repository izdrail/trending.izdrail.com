"""Optional egress proxy for the providers that datacenter IPs get blocked on (Reddit, Google Trends interest).

Per-provider env wins (REDDIT_PROXY, GOOGLE_TRENDS_INTEREST_PROXY), else TRENDING_SCRAPE_PROXY. Unset means a direct
connection, exactly as before. Other providers never use a proxy. The proxy URL may hold credentials, so it is never logged."""
from typing import Dict, Optional

PROXIED = {"reddit": "REDDIT_PROXY", "google_trends_interest": "GOOGLE_TRENDS_INTEREST_PROXY"}
SHARED = "TRENDING_SCRAPE_PROXY"


def proxy_for(provider: str, env: Dict[str, str]) -> Optional[str]:
    name = PROXIED.get(provider)
    if not name:
        return None
    return (env.get(name) or env.get(SHARED) or "").strip() or None

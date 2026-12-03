from __future__ import annotations

from typing import List, Optional

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult, Question
from app.providers.registry import register
from app.providers.impl._util import utcnow_hour

PREFIXES = ("what", "why", "how", "when", "where", "who", "which", "can", "is", "are", "does", "should", "will")
SOURCES = {
    "google": ("https://suggestqueries.google.com/complete/search", {"client": "firefox", "hl": "en"}),
    "youtube": ("https://suggestqueries.google.com/complete/search", {"client": "firefox", "ds": "yt", "hl": "en"}),
}


def parse_suggestions(payload) -> List[str]:
    """Firefox-client format: [query, [suggestion, ...]]."""
    if isinstance(payload, list) and len(payload) > 1 and isinstance(payload[1], list):
        return [s for s in payload[1] if isinstance(s, str)]
    return []


@register
class AutocompleteProvider(Provider):
    name = "autocomplete"
    display_name = "Search suggestions (questions)"
    capabilities = Capabilities(questions=True)
    default_interval_minutes = 720
    terms_note = "Google and YouTube public suggest endpoints, queried with question prefixes (what/why/how...). Light volume, sequential."

    async def _ask(self, ctx: CollectContext, keyword: str, limit_prefixes: Optional[int] = None) -> CollectionResult:
        now = utcnow_hour()
        seen, qs = set(), []
        for prefix in PREFIXES[:limit_prefixes]:
            for src, (url, params) in SOURCES.items():
                payload = await ctx.http.get_json(url, params={**params, "q": f"{prefix} {keyword}"})
                for s in parse_suggestions(payload):
                    key = s.strip().lower()
                    if key in seen or keyword.lower() not in key:
                        continue
                    seen.add(key)
                    qs.append(Question(provider=self.name, text=s.strip(), keyword=keyword, captured_at=now,
                                       source_url=f"https://www.google.com/search?q={s.strip().replace(' ', '+')}",
                                       extra={"source": src, "prefix": prefix}))
        return CollectionResult(questions=qs)

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        out = CollectionResult()
        for kw in ctx.keywords[:20]:
            out.questions.extend((await self._ask(ctx, kw)).questions)
        return out

    async def search(self, ctx: CollectContext, keyword: str, geo: Optional[str] = None) -> CollectionResult:
        return await self._ask(ctx, keyword.strip())

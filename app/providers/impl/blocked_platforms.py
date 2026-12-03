"""Documented stubs for platforms with no usable free public API. Status is always `blocked`; never scheduled.
See docs/providers-blocked.md for the reasoning and what would unblock each one."""
from __future__ import annotations

from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult
from app.providers.registry import register


class _Blocked(Provider):
    capabilities = Capabilities(social=True)

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        raise RuntimeError(f"{self.name} is blocked: {self.blocker}")


def _stub(name: str, display: str, blocker: str, terms: str):
    cls = type(f"{display.replace(' ', '').replace('/', '')}Stub", (_Blocked,), {
        "name": name, "display_name": display, "blocker": blocker, "terms_note": terms})
    return register(cls)


_stub("x", "X (Twitter)", "API is pay-per-request only; no free read access. Needs explicit budget approval.",
      "Trends endpoints need a paid tier. Not used.")
_stub("tiktok", "TikTok", "Research API is limited to approved academic researchers; Creative Center has no API or open terms.",
      "Scraping is against TikTok terms. Not used.")
_stub("instagram", "Instagram", "No public trending/hashtag API (Graph API only covers accounts you own).",
      "Not used.")
_stub("facebook", "Facebook", "No public trends API; Content Library is restricted to vetted researchers.",
      "Not used.")
_stub("threads", "Threads", "Public API covers your own account only; no trending or search at scale.",
      "Not used.")
_stub("linkedin", "LinkedIn", "No public trends/news API; terms forbid scraping.", "Not used.")
_stub("pinterest", "Pinterest", "Trends API requires an approved business partner app.", "Not used.")
_stub("quora", "Quora", "No public API; terms forbid scraping.", "Not used.")
_stub("bing", "Bing Trends / Search", "Bing Search APIs were retired in 2025; no replacement with trend data.",
      "Not used.")

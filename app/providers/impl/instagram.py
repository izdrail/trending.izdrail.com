"""Instagram providers (U1 skeleton). Official Graph API only, no scraping, no paid third-party APIs.
Collectors land in U3 (hashtags) and U4 (audio). Until then, and until a Meta app with Instagram Public Content Access
is approved, these stay UNAVAILABLE (INSTAGRAM_ENABLED unset) and never run. See docs/instagram.md."""
from __future__ import annotations

from app.core.instagram import PROVIDER_AUDIO, PROVIDER_HASHTAG
from app.providers.base import Capabilities, CollectContext, Provider
from app.providers.dto import CollectionResult
from app.providers.registry import register

_ENV = ("INSTAGRAM_ENABLED", "IG_ACCESS_TOKEN", "IG_USER_ID")


class _InstagramBase(Provider):
    required_env = _ENV
    capabilities = Capabilities(social=True, trending=True)

    async def collect(self, ctx: CollectContext) -> CollectionResult:
        raise RuntimeError(f"{self.name} collector is not implemented yet")


@register
class InstagramHashtagProvider(_InstagramBase):
    name = PROVIDER_HASHTAG
    display_name = "Instagram hashtags (sampled)"
    default_interval_minutes = 120
    terms_note = ("Instagram Graph API hashtag search (recent_media, 24h window, max 30 unique hashtags per 7 days). "
                  "Counts are samples, labelled estimate. No views, reach, usernames or caption text are stored.")


@register
class InstagramAudioProvider(_InstagramBase):
    name = PROVIDER_AUDIO
    display_name = "Instagram trending audio"
    default_interval_minutes = 180
    terms_note = ("Instagram Audio API (GET /ig_audio, Facebook Login). Stores audio id, title, artist and trending rank "
                  "history. Usage counts are not exposed by the API and are never shown.")

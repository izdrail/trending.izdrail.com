"""Provider contract. FROZEN: lanes B-E code against this (see docs/api-contract.md)."""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Awaitable, Callable, Dict, List, Optional

from app.providers.dto import CollectionResult


class ProviderStatus(str, Enum):
    AVAILABLE = "available"      # configured and enabled
    UNAVAILABLE = "unavailable"  # missing credentials/config
    DISABLED = "disabled"        # turned off by env
    BLOCKED = "blocked"          # no viable public API; documented blocker, never runs


@dataclass(frozen=True)
class Capabilities:
    trending: bool = False
    interest_history: bool = False
    news: bool = False
    questions: bool = False
    videos: bool = False
    social: bool = False
    geo: bool = False
    categories: bool = False


@dataclass
class CollectContext:
    """Everything a provider may use. Providers must not touch the DB or globals directly."""
    http: "object"                 # app.providers.http.HttpClient
    geos: List[str] = field(default_factory=lambda: ["US", "GB"])
    keywords: List[str] = field(default_factory=list)  # tracked keywords to refresh (may be empty)
    env: Dict[str, str] = field(default_factory=dict)


class Provider(abc.ABC):
    #: unique lowercase id, used in DB rows and API
    name: str = ""
    display_name: str = ""
    capabilities: Capabilities = Capabilities()
    #: how often the scheduler should call collect()
    default_interval_minutes: int = 60
    #: env vars that must be non-empty for the provider to be AVAILABLE
    required_env: tuple = ()
    #: terms / attribution / licensing note shown in the UI and docs
    terms_note: str = ""
    #: if set, provider is BLOCKED and never scheduled; text explains why
    blocker: Optional[str] = None

    def status(self, env: Dict[str, str], enabled: bool = True) -> ProviderStatus:
        if self.blocker:
            return ProviderStatus.BLOCKED
        if not enabled:
            return ProviderStatus.DISABLED
        if any(not env.get(k) for k in self.required_env):
            return ProviderStatus.UNAVAILABLE
        return ProviderStatus.AVAILABLE

    @abc.abstractmethod
    async def collect(self, ctx: CollectContext) -> CollectionResult:
        """Fetch the latest data. Raise on failure; the scheduler records it and backs off."""

    async def search(self, ctx: CollectContext, keyword: str, geo: Optional[str] = None) -> CollectionResult:
        """Optional on-demand lookup for a keyword. Default: not supported."""
        return CollectionResult()

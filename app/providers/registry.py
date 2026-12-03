from __future__ import annotations

import os
from typing import Dict, List, Optional, Type

from app.providers.base import Provider, ProviderStatus

_REGISTRY: Dict[str, Provider] = {}


def register(cls: Type[Provider]) -> Type[Provider]:
    """Class decorator: instantiate and register a provider by its name."""
    inst = cls()
    if not inst.name:
        raise ValueError(f"{cls.__name__} has no name")
    if inst.name in _REGISTRY:
        raise ValueError(f"duplicate provider {inst.name}")
    _REGISTRY[inst.name] = inst
    return cls


def all_providers() -> List[Provider]:
    return list(_REGISTRY.values())


def get_provider(name: str) -> Optional[Provider]:
    return _REGISTRY.get(name)


def clear_registry() -> None:  # tests only
    _REGISTRY.clear()


def is_enabled(name: str, env: Optional[Dict[str, str]] = None) -> bool:
    """PROVIDER_<NAME>_ENABLED=false disables one; PROVIDERS_DISABLED=a,b disables several."""
    env = os.environ if env is None else env
    flag = env.get(f"PROVIDER_{name.upper()}_ENABLED")
    if flag is not None and flag.strip().lower() in ("0", "false", "no", "off"):
        return False
    disabled = {x.strip() for x in env.get("PROVIDERS_DISABLED", "").split(",") if x.strip()}
    return name not in disabled


def provider_status(p: Provider, env: Optional[Dict[str, str]] = None) -> ProviderStatus:
    env = dict(os.environ) if env is None else env
    return p.status(env, is_enabled(p.name, env))


def discover() -> None:
    """Import every module in app.providers.impl so their @register decorators run."""
    import importlib
    import pkgutil

    import app.providers.impl as impl

    for m in pkgutil.iter_modules(impl.__path__):
        importlib.import_module(f"app.providers.impl.{m.name}")

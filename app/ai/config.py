import os


def _b(name: str, default: str) -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes")


class AISettings:
    """Read lazily from env so tests can override. No auth on the Ollama host: server-side calls only."""

    @property
    def base_url(self) -> str:
        return os.getenv("AI_BASE_URL", "https://ai.izdrail.com").rstrip("/")

    @property
    def model(self) -> str:
        return os.getenv("AI_MODEL", "gemma3:4b")

    @property
    def ask_model(self) -> str:
        # qwen3 ignores think:false on this relay and answers with reasoning text; Ask uses a non-thinking model.
        return os.getenv("AI_ASK_MODEL", "gemma3:4b")

    @property
    def timeout(self) -> float:
        return float(os.getenv("AI_TIMEOUT_SECONDS", "90"))

    @property
    def cache_ttl(self) -> int:
        return int(os.getenv("AI_CACHE_TTL_SECONDS", "3600"))

    @property
    def insight_ttl_hours(self) -> int:
        return int(os.getenv("AI_INSIGHT_TTL_HOURS", "6"))

    @property
    def enabled(self) -> bool:
        return _b("AI_ENABLED", "true")

    @property
    def max_prompt_rows(self) -> int:
        return int(os.getenv("AI_MAX_PROMPT_ROWS", "40"))


ai_settings = AISettings()

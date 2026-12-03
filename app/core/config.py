import os


class Settings:
    APP_TITLE = "TrendsPy API"
    APP_DESCRIPTION = "An API wrapper for Google Trends analysis using TrendsPy"
    APP_VERSION = "0.0.1"
    DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./trends.db")
    CACHE_TTL = int(os.getenv("CACHE_TTL", 3600))  # Cache time-to-live in seconds
    CACHE_MAXSIZE = int(os.getenv("CACHE_MAXSIZE", 100))  # Maximum cache size
    RATE_LIMIT_PERIOD = int(os.getenv("RATE_LIMIT_PERIOD", 10))  # Period in seconds
    RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", 30))  # Max requests per period
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    DATA_DIR = os.getenv("DATA_DIR", "./data")
    RETENTION_SIGNALS_DAYS = int(os.getenv("RETENTION_SIGNALS_DAYS", 120))      # raw signals (day snapshots are kept)
    RETENTION_HOUR_SNAPSHOTS_DAYS = int(os.getenv("RETENTION_HOUR_SNAPSHOTS_DAYS", 14))
    RETENTION_RUNS_DAYS = int(os.getenv("RETENTION_RUNS_DAYS", 30))
    SCHEDULER_ENABLED = os.getenv("SCHEDULER_ENABLED", "true").lower() in ("1", "true", "yes")
    SCHEDULER_TICK_SECONDS = int(os.getenv("SCHEDULER_TICK_SECONDS", 30))
    HTTP_USER_AGENT = os.getenv(
        "HTTP_USER_AGENT",
        "TrendsIntelligence/1.0 (+https://trending.izdrail.com)",
    )




settings = Settings()

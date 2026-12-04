import logging
from pathlib import Path

from app.core.config import settings


def quiet_http_loggers() -> None:
    """httpx/httpcore log full request URLs at INFO, including query-string tokens (e.g. a YouTube key), bypassing
    app.core.redact. Keep them at WARNING. Tokens must still go in headers where the API allows (#54)."""
    for n in ("httpx", "httpcore"):
        logging.getLogger(n).setLevel(logging.WARNING)


def setup_logging() -> logging.Logger:
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_dir / "api.log"), logging.StreamHandler()],
        force=False,
    )
    quiet_http_loggers()
    return logging.getLogger("trendspy_api")


logger = setup_logging()

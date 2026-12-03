import logging
from pathlib import Path

from app.core.config import settings


def setup_logging() -> logging.Logger:
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    logging.basicConfig(
        level=getattr(logging, settings.LOG_LEVEL),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_dir / "api.log"), logging.StreamHandler()],
        force=False,
    )
    return logging.getLogger("trendspy_api")


logger = setup_logging()

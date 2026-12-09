"""Serve the Vue SPA (web/dist) at / with history-mode fallback; it is the only UI."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse

DIST = Path("web/dist")
RESERVED = ("api", "static", "docs", "redoc", "openapi.json", "healthz")


def spa_index() -> Path:
    return DIST / "index.html"


def register(app: FastAPI) -> None:
    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        first = path.split("/", 1)[0]
        if first in RESERVED:
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        root = DIST.resolve()
        f = (DIST / path).resolve()
        if path and f.is_file() and root in f.parents:  # real asset (also blocks path traversal)
            return FileResponse(f)
        if "." in path.rsplit("/", 1)[-1]:  # missing asset: a real 404, not index.html
            return JSONResponse(status_code=404, content={"detail": "Not Found"})
        if spa_index().exists():
            # no-cache: the browser must revalidate index.html so a new deploy's hashed bundle is picked up.
            return FileResponse(spa_index(), headers={"Cache-Control": "no-cache"})
        return JSONResponse(status_code=404, content={"error": "UI not built", "message": "web/dist is missing."})

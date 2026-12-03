"""Serve the Vue SPA (web/dist) at / with history-mode fallback; the old UI lives at /legacy until parity."""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

DIST = Path("web/dist")
RESERVED = ("api", "legacy", "static", "docs", "redoc", "openapi.json", "healthz", "ui")


def spa_index() -> Path:
    return DIST / "index.html"


def register(app: FastAPI) -> None:
    legacy = Path("static/index.html")

    @app.get("/legacy", include_in_schema=False)
    def legacy_redirect():
        return RedirectResponse("/legacy/")

    @app.get("/legacy/", include_in_schema=False)
    def legacy_ui():
        if not legacy.exists():
            return JSONResponse(status_code=404, content={"error": "legacy UI not found"})
        return FileResponse(legacy)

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
            return FileResponse(spa_index())
        return JSONResponse(status_code=404, content={"error": "UI not built", "message": "web/dist is missing."})

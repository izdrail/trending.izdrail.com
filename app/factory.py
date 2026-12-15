from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.routers import trading as trading_router
from app.api.routers import admin, comparisons, exports, meta, news, providers, social, system, trending, trends, v2, watchlist
from app.core.config import settings
from app.core.logging import logger
from app.core.middleware import register_middleware
from app.db.migrations import run_migrations
from app.db.session import SessionLocal, engine
from app.jobs.scheduler import Scheduler
from app.providers.registry import discover


def create_app(start_scheduler: bool = None) -> FastAPI:
    start = settings.SCHEDULER_ENABLED if start_scheduler is None else start_scheduler

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        from app.trading import guards as trading_guards
        trading_guards.check_environment()  # refuses to start if anything points at live trading
        run_migrations(engine)
        discover()
        logger.info("Starting TrendsPy API v%s", settings.APP_VERSION)
        if start:
            app.state.scheduler = Scheduler(SessionLocal)
            app.state.scheduler.start(settings.SCHEDULER_TICK_SECONDS)
            from app.trading.collector import start_collector
            app.state.trading_collector = start_collector(SessionLocal)
            from app.trading import scrape
            app.state.trading_scraper = scrape.start_loop(SessionLocal)
        from app.traffic.scheduler import TrafficScheduler
        app.state.traffic_scheduler = TrafficScheduler(SessionLocal)
        app.state.traffic_scheduler.start()
        from app.shorts.client import enabled as shorts_enabled
        from app.shorts.sync import ShortsSync
        shorts_enabled()  # warm process credential state only when explicitly enabled; no request to Shorts
        app.state.shorts_sync = ShortsSync(SessionLocal)
        app.state.shorts_sync.start()
        yield
        if getattr(app.state, "shorts_sync", None):
            await app.state.shorts_sync.stop()
        if getattr(app.state, "traffic_scheduler", None):
            await app.state.traffic_scheduler.stop()
        for t in ("trading_collector", "trading_scraper"):
            if getattr(app.state, t, None):
                getattr(app.state, t).cancel()
        if getattr(app.state, "scheduler", None):
            await app.state.scheduler.stop()
        logger.info("Shutting down API")

    app = FastAPI(title=settings.APP_TITLE, description=settings.APP_DESCRIPTION,
                  version=settings.APP_VERSION, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])
    Path("static").mkdir(exist_ok=True)
    app.mount("/static", StaticFiles(directory="static"), name="static")
    register_middleware(app)
    from app.shorts.admission import Admission, ShortsBodyLimit
    app.state.shorts_admission = Admission()
    app.add_middleware(ShortsBodyLimit)
    from app.core import auth
    auth.register(app)  # outermost gate: session required for every data route

    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse

    @app.exception_handler(RequestValidationError)
    async def _validation(request, exc):  # pydantic 2.x puts non-serialisable objects in errors (QA #29)
        errs = [{"loc": list(e.get("loc", [])), "msg": str(e.get("msg", "")), "type": str(e.get("type", ""))} for e in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errs})
    @app.get("/healthz", include_in_schema=False)
    def healthz():
        return {"ok": True}

    for r in (system, trends, trending, meta, exports, comparisons, admin, providers, v2, social, news, watchlist):
        app.include_router(r.router)
    from app.api.routers import ai as ai_router  # lane E
    app.include_router(ai_router.router)
    app.include_router(trading_router.router)
    from app.traffic.router import router as traffic_router
    app.include_router(traffic_router)
    from app.api.routers import instagram as instagram_router
    app.include_router(instagram_router.router)
    from app.shorts.router import availability_router, router as shorts_router
    app.include_router(availability_router)
    app.include_router(shorts_router)
    from app import spa
    spa.register(app)  # last: catch-all must not shadow API routes
    return app

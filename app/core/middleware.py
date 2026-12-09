import time

from fastapi import FastAPI, Request

from app.core.logging import logger
from app.db.legacy_models import ApiRequest
from app.db.session import SessionLocal


def register_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def origin_guard(request: Request, call_next):
        # CSRF defense in depth on top of SameSite=Lax session cookies: a
        # mutating request that carries an Origin header from another site is
        # rejected. Same-origin SPA fetches send Origin matching the Host.
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin:
                from urllib.parse import urlparse

                from fastapi.responses import JSONResponse

                origin_host = urlparse(origin).netloc.lower()
                host = (request.headers.get("host") or "").lower()
                if origin_host and host and origin_host != host:
                    return JSONResponse({"detail": "cross-origin mutating request rejected"}, status_code=403)
        return await call_next(request)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        start_time = time.time()
    
        # Process the request
        try:
            response = await call_next(request)
            status_code = response.status_code
        except Exception as e:
            logger.exception("Request failed")
            status_code = 500
            raise e
        finally:
            process_time = time.time() - start_time
        
        # Log request details
        try:
            db = SessionLocal()
            log_entry = ApiRequest(
                endpoint=request.url.path,
                ip_address=request.client.host,
                params=dict(request.query_params),
                status_code=status_code,
                response_time=process_time
            )
            db.add(log_entry)
            db.commit()
        except Exception as e:
            logger.error(f"Failed to log request: {e}")
        finally:
            db.close()
    
        return response


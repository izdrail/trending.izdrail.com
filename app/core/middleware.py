import time

from fastapi import FastAPI, Request

from app.core.logging import logger
from app.db.legacy_models import ApiRequest
from app.db.session import SessionLocal


def register_middleware(app: FastAPI) -> None:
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


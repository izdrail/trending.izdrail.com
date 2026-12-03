from app.api.common import *  # noqa: F401,F403
from app.api.common import static_dir

router = APIRouter()


@router.get("/", include_in_schema=False)
def read_root():
    """The SPA is the only UI."""
    from app.spa import spa_index
    if not spa_index().exists():
        return JSONResponse(status_code=404, content={"error": "UI not built", "message": "web/dist is missing."})
    return FileResponse(spa_index())

@router.get("/api/v1/version")
@version(1)
def get_version():
    """Get API version information"""
    return {
        "version": settings.APP_VERSION,
        "release_date": "2025-05-04",
        "changes": [
            "Initial API release",
            "Support for all TrendsPy features",
            "Database persistence",
            "Caching",
            "Rate limiting"
        ]
    }

@router.get("/api/v1/health")
@version(1)
def health_check():
    """API health check endpoint"""
    try:
        # Check database connection
        db = SessionLocal()
        db.execute(text("SELECT 1")).fetchone()
        db.close()
        
        # Check TrendsPy client
        tr = get_trends_client()
        
        return {
            "status": "healthy",
            "database": "connected",
            "trendspy_client": "initialized",
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        logger.exception("Health check failed")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


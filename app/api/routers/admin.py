from app.api.common import *  # noqa: F401,F403
from app.api.common import static_dir

router = APIRouter()


@router.get("/api/v1/stats")
@version(1)
async def get_api_stats_v1(
    request: Request,
    days: Optional[int] = Query(7, description="Number of days to look back"),
    db: Session = Depends(get_db)
):
    """Get API usage statistics"""
    await check_rate_limit(request)
    
    # Calculate time range
    end_date = datetime.utcnow()
    start_date = end_date - timedelta(days=days)
    
    # Get total requests
    total_requests = db.query(func.count(ApiRequest.id))\
        .filter(ApiRequest.timestamp >= start_date)\
        .scalar()
    
    # Get requests by endpoint
    requests_by_endpoint = db.query(
            ApiRequest.endpoint,
            func.count(ApiRequest.id).label("count"),
            func.avg(ApiRequest.response_time).label("avg_response_time")
        )\
        .filter(ApiRequest.timestamp >= start_date)\
        .group_by(ApiRequest.endpoint)\
        .order_by(text("count DESC"))\
        .all()
    
    # Get requests by status code
    requests_by_status = db.query(
            ApiRequest.status_code,
            func.count(ApiRequest.id).label("count")
        )\
        .filter(ApiRequest.timestamp >= start_date)\
        .group_by(ApiRequest.status_code)\
        .order_by(text("count DESC"))\
        .all()
    
    # Get requests by day
    requests_by_day = db.query(
            func.date(ApiRequest.timestamp).label("date"),
            func.count(ApiRequest.id).label("count")
        )\
        .filter(ApiRequest.timestamp >= start_date)\
        .group_by(text("date"))\
        .order_by(text("date"))\
        .all()
    
    return {
        "period": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "days": days
        },
        "total_requests": total_requests,
        "requests_by_endpoint": [
            {
                "endpoint": endpoint,
                "count": count,
                "avg_response_time": round(avg_response_time, 3)
            }
            for endpoint, count, avg_response_time in requests_by_endpoint
        ],
        "requests_by_status": [
            {
                "status_code": status_code,
                "count": count
            }
            for status_code, count in requests_by_status
        ],
        "requests_by_day": [
            {
                "date": date.isoformat() if hasattr(date, "isoformat") else str(date),
                "count": count
            }
            for date, count in requests_by_day
        ]
    }


@router.delete("/api/v1/cache")
@version(1)
async def clear_cache_v1(request: Request):
    """Clear the API cache"""
    await check_rate_limit(request)
    
    # Require admin authorization (simplified for example)
    api_key = request.headers.get("X-API-Key")
    admin_key = os.getenv("ADMIN_API_KEY")
    if not admin_key or api_key != admin_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin API key required"
        )
    
    # Clear the cache
    request_cache.clear()
    
    return {"message": "Cache cleared successfully"}



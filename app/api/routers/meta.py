from app.api.common import *  # noqa: F401,F403
from app.api.common import static_dir

from app.core.runtime import upstream_error

router = APIRouter()


@router.get("/api/v1/categories")
@version(1)
async def categories_v1(
    request: Request,
    find: Optional[str] = Query(None, description="Text to search for in categories")
):
    """Get available categories, optionally filtered by search text"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    # This data rarely changes, so we can cache it longer
    cache_key_str = cache_key("categories", find=find)
    
    if cache_key_str in request_cache:
        logger.info(f"Cache hit for {cache_key_str}")
        return request_cache[cache_key_str]
    
    try:
        result = tr.categories(find=find)
        request_cache[cache_key_str] = result
        return result
    except Exception as e:
        logger.exception("categories_v1 failed")
        raise upstream_error(e)

@router.get("/api/v1/geo")
@version(1)
async def geo_v1(
    request: Request,
    find: Optional[str] = Query(None, description="Text to search for in geographic locations")
):
    """Get available geographic locations, optionally filtered by search text"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    # This data rarely changes, so we can cache it longer
    cache_key_str = cache_key("geo", find=find)
    
    if cache_key_str in request_cache:
        logger.info(f"Cache hit for {cache_key_str}")
        return request_cache[cache_key_str]
    
    try:
        if find:
            result = tr.geo(find=find)
        else:  # trendspy 0.1.6 .geo() without find reads a removed attribute; use the index directly
            tr.geo(find="United")  # populates the language cache
            result = list(tr._geo_cache[tr.language].name_to_item.values())
        request_cache[cache_key_str] = result
        return result
    except Exception as e:
        logger.exception("geo_v1 failed")
        raise upstream_error(e)

@router.get("/api/v1/history")
@version(1)
async def history_v1(
    request: Request,
    keyword: Optional[str] = Query(None, description="Filter by keyword"),
    geo: Optional[str] = Query(None, description="Filter by geographical location"),
    cat: Optional[str] = Query(None, description="Filter by category"),
    days: Optional[int] = Query(30, description="Number of days to look back"),
    limit: Optional[int] = Query(100, description="Maximum number of records to return"),
    offset: Optional[int] = Query(0, description="Number of records to skip"),
    db: Session = Depends(get_db)
):
    """Get historical interest over time data"""
    await check_rate_limit(request)
    
    query = db.query(InterestOverTime)
    
    if keyword:
        query = query.filter(InterestOverTime.keyword == keyword)
    if geo:
        query = query.filter(InterestOverTime.geo == geo)
    if cat:
        query = query.filter(InterestOverTime.cat == cat)
    if days:
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        query = query.filter(InterestOverTime.timestamp >= cutoff_date)
    
    total = query.count()
    
    query = query.order_by(InterestOverTime.timestamp.desc())
    query = query.offset(offset).limit(limit)
    
    results = [
        {
            "id": row.id,
            "request_id": row.request_id,
            "keyword": row.keyword,
            "geo": row.geo,
            "cat": row.cat,
            "timeframe": row.timeframe,
            "data": row.data,
            "timestamp": row.timestamp.isoformat()
        } for row in query.all()
    ]
    
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "results": results
    }


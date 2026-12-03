from app.api.common import *  # noqa: F401,F403
from app.api.common import static_dir

router = APIRouter()


@router.get("/api/v1/trending_now")
@version(1)
async def trending_now_v1(
    request: Request,
    geo: Optional[str] = Query(None, description="Geographical location code")
):
    """Get trending searches right now"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    # Check cache but with short TTL (5 minutes for trending data)
    cache_key_str = cache_key("trending_now", geo=geo)
    
    current_time = time.time()
    if cache_key_str in request_cache:
        cache_time, cache_data = request_cache[cache_key_str]
        # Use a shorter TTL (5 minutes) for trending data
        if current_time - cache_time < 300:  
            logger.info(f"Cache hit for {cache_key_str}")
            return cache_data
    
    try:
        data = tr.trending_now(geo=geo)
        result = [item.__dict__ if hasattr(item, '__dict__') else str(item) for item in data]
        request_cache[cache_key_str] = (current_time, result)
        return result
    except Exception as e:
        logger.exception("trending_now_v1 failed, falling back to the RSS feed")
        try:
            data = tr.trending_now_by_rss(geo=geo)
            result = [vars(item) if hasattr(item, "__dict__") else str(item) for item in data]
            request_cache[cache_key_str] = (current_time, result)
            return JSONResponse(content=json.loads(json.dumps(result, default=str)),
                                headers={"X-Data-Source": "google-trends-rss-fallback"})
        except Exception:
            logger.exception("trending_now RSS fallback failed")
            raise HTTPException(status_code=503, detail=f"Google Trends is throttling this server: {e}")

@router.get("/api/v1/trending_now_by_rss")
@version(1)
async def trending_now_by_rss_v1(
    request: Request,
    geo: Optional[str] = Query(None, description="Geographical location code")
):
    """Get trending searches by RSS feed"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    # Check cache but with short TTL
    cache_key_str = cache_key("trending_now_by_rss", geo=geo)
    
    current_time = time.time()
    if cache_key_str in request_cache:
        cache_time, cache_data = request_cache[cache_key_str]
        # Use a shorter TTL (5 minutes) for trending data
        if current_time - cache_time < 300:  
            logger.info(f"Cache hit for {cache_key_str}")
            return cache_data
    
    try:
        data = tr.trending_now_by_rss(geo=geo)
        result = [vars(item) if hasattr(item, "__dict__") else str(item) for item in data]
        request_cache[cache_key_str] = (current_time, result)
        return result
    except Exception as e:
        logger.exception("trending_now_by_rss_v1 failed")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/v1/trending_now_news_by_ids")
@version(1)
async def trending_now_news_by_ids_v1(
    request: Request,
    news_tokens: List[str] = Query(..., description="News tokens to fetch"),
    max_news: Optional[int] = Query(3, description="Maximum number of news items to return")
):
    """Get trending news by IDs"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    try:
        data = tr.trending_now_news_by_ids(news_tokens, max_news=max_news)
        return [vars(article) if hasattr(article, '__dict__') else str(article) for article in data]
    except Exception as e:
        logger.exception("trending_now_news_by_ids_v1 failed")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/v1/trending_now_showcase_timeline")
@version(1)
async def trending_now_showcase_timeline_v1(
    request: Request,
    keywords: List[str] = Query(..., description="Keywords to analyze"),
    timeframe: str = Query(..., description="Timeframe for analysis")
):
    """Get trending showcase timeline"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    try:
        df = tr.trending_now_showcase_timeline(keywords, timeframe=timeframe)
        return df.to_dict()
    except Exception as e:
        logger.exception("trending_now_showcase_timeline_v1 failed")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/ui")
@version(1)
async def get_ui():
    """Serve the meme scraper UI from static files"""
    ui_file = static_dir / "index.html"

    if not ui_file.exists():
        return JSONResponse(
            status_code=404,
            content={
                "error": "UI file not found",
                "message": "Please create static/index.html file. See the documentation for the HTML template."
            }
        )

    return FileResponse(ui_file)




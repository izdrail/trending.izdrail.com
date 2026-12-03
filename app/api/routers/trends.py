from app.api.common import *  # noqa: F401,F403
from app.api.common import static_dir

router = APIRouter()


@router.post("/api/v1/interest_over_time")
@version(1)
async def interest_over_time_v1(
    request: Request,
    data: InterestOverTimeRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Get interest over time data for keywords"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    request_id = str(uuid.uuid4())
    
    # Check cache
    cache_key_str = cache_key(
        "interest_over_time", 
        data.keywords, 
        geo=data.geo, 
        cat=data.cat, 
        timeframe=data.timeframe
    )
    
    if cache_key_str in request_cache:
        logger.info(f"Cache hit for {cache_key_str}")
        return request_cache[cache_key_str]
    
    try:
        df = tr.interest_over_time(
            data.keywords, 
            geo=data.geo, 
            cat=data.cat, 
            timeframe=data.timeframe
        )
        
        result = df.to_dict()
        request_cache[cache_key_str] = result
        
        # Store data asynchronously
        def save_to_db():
            try:
                for keyword in data.keywords:
                    if keyword in df:
                        entry = InterestOverTime(
                            request_id=request_id,
                            keyword=keyword,
                            geo=data.geo,
                            cat=data.cat,
                            timeframe=data.timeframe,
                            data=json.loads(df[keyword].to_json())
                        )
                        db.add(entry)
                db.commit()
            except Exception as e:
                logger.error(f"Failed to save interest_over_time data: {e}")
                db.rollback()
        
        background_tasks.add_task(save_to_db)
        return result
        
    except Exception as e:
        logger.exception("interest_over_time_v1 failed")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/v1/interest_by_region")
@version(1)
async def interest_by_region_v1(
    request: Request,
    keyword: str = Query(..., description="Keyword to analyze"),
    geo: Optional[str] = Query(None, description="Geographical location code"),
    resolution: Optional[str] = Query(None, description="Geographic resolution (e.g. COUNTRY, REGION)")
):
    """Get interest by region data for a keyword"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    # Check cache
    cache_key_str = cache_key("interest_by_region", keyword, geo=geo, resolution=resolution)
    
    if cache_key_str in request_cache:
        logger.info(f"Cache hit for {cache_key_str}")
        return request_cache[cache_key_str]
    
    try:
        df = tr.interest_by_region(keyword, geo=geo, resolution=resolution)
        result = df.to_dict()
        request_cache[cache_key_str] = result
        return result
    except Exception as e:
        logger.exception("interest_by_region_v1 failed")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/v1/related_queries")
@version(1)
async def related_queries_v1(
    request: Request,
    keyword: str = Query(..., description="Keyword to analyze")
):
    """Get related queries for a keyword"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    # Check cache
    cache_key_str = cache_key("related_queries", keyword)
    
    if cache_key_str in request_cache:
        logger.info(f"Cache hit for {cache_key_str}")
        return request_cache[cache_key_str]
    
    try:
        result = tr.related_queries(keyword)
        request_cache[cache_key_str] = result
        return result
    except Exception as e:
        logger.exception("related_queries_v1 failed")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/v1/related_topics")
@version(1)
async def related_topics_v1(
    request: Request,
    keyword: str = Query(..., description="Keyword to analyze")
):
    """Get related topics for a keyword"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    
    # Check cache
    cache_key_str = cache_key("related_topics", keyword)
    
    if cache_key_str in request_cache:
        logger.info(f"Cache hit for {cache_key_str}")
        return request_cache[cache_key_str]
    
    try:
        result = tr.related_topics(keyword)
        request_cache[cache_key_str] = result
        return result
    except Exception as e:
        logger.exception("related_topics_v1 failed")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/api/v1/analyze_trends")
@version(1)
async def analyze_trends_v1(
    request: Request,
    keyword: str = Query(..., description="Keyword to analyze")
):
    """Analyze sentiment and themes of related queries using NLTK/TextBlob"""
    await check_rate_limit(request)
    
    tr = get_trends_client()
    cache_key_str = cache_key("analyze_trends", keyword)
    
    if cache_key_str in request_cache:
        logger.info(f"Cache hit for {cache_key_str}")
        return request_cache[cache_key_str]
    
    try:
        # Fetch related queries
        related = tr.related_queries(keyword)
        if not related or keyword not in related:
            return {
                "sentiment": {"polarity": 0.0, "subjectivity": 0.0},
                "common_words": [],
                "top_queries_analysis": [],
                "rising_queries_analysis": [],
                "message": "No related queries data available for this keyword"
            }
            
        data = related[keyword]
        top_df = data.get('top')
        rising_df = data.get('rising')
        
        all_text = []
        top_analysis = []
        rising_analysis = []
        
        # Analyze Top Queries
        if top_df is not None:
            for _, row in top_df.iterrows():
                query_text = row['query']
                all_text.append(query_text)
                blob = TextBlob(query_text)
                top_analysis.append({
                    "query": query_text,
                    "value": row['value'],
                    "sentiment": blob.sentiment.polarity,
                    "subjectivity": blob.sentiment.subjectivity
                })
                
        # Analyze Rising Queries
        if rising_df is not None:
            for _, row in rising_df.iterrows():
                query_text = row['query']
                all_text.append(query_text)
                blob = TextBlob(query_text)
                rising_analysis.append({
                    "query": query_text,
                    "value": row['value'],
                    "sentiment": blob.sentiment.polarity,
                    "subjectivity": blob.sentiment.subjectivity
                })
        
        # Overall Analysis
        full_text = " ".join(all_text)
        blob = TextBlob(full_text)
        
        # Common Words (excluding basic stopwords)
        # Note: We rely on NLTK/TextBlob for some stopword handling, but let's do a simple manual filter too
        words = re.findall(r'\b[a-z]{3,}\b', full_text.lower())
        stopwords = {'the', 'and', 'for', 'with', 'that', 'this', 'from', 'what', 'how', 'why', 'who', 'when', 'where', 'top', 'best', 'vs'}
        filtered_words = [w for w in words if w not in stopwords and w != keyword.lower()]
        common = [{"word": w, "count": c} for w, c in Counter(filtered_words).most_common(20)]
        
        result = {
            "keyword": keyword,
            "sentiment": {
                "polarity": blob.sentiment.polarity,
                "subjectivity": blob.sentiment.subjectivity
            },
            "common_words": common,
            "top_queries_analysis": top_analysis,
            "rising_queries_analysis": rising_analysis
        }
        
        request_cache[cache_key_str] = result
        return result
        
    except Exception as e:
        logger.exception("analyze_trends_v1 failed")
        raise HTTPException(status_code=500, detail=str(e))


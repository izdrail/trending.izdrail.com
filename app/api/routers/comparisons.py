from app.api.common import *  # noqa: F401,F403
from app.api.common import static_dir

from app.core.runtime import upstream_error

router = APIRouter()


@router.post("/api/v1/comparisons")
@version(1)
async def create_comparison_v1(
    request: Request,
    data: ComparisonCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Create a new keyword comparison"""
    await check_rate_limit(request)
    
    try:
        # Create comparison record
        comparison = Comparison(
            title=data.title,
            description=data.description,
            keywords=data.keywords,
            geo=data.geo,
            timeframe=data.timeframe,
            cat=data.cat
        )
        db.add(comparison)
        db.commit()
        db.refresh(comparison)
        
        # Start background task to fetch comparison data
        def fetch_comparison_data():
            try:
                tr = get_trends_client()
                df = tr.interest_over_time(
                    data.keywords,
                    geo=data.geo,
                    cat=data.cat,
                    timeframe=data.timeframe
                )
                
                # Update comparison with data
                session = SessionLocal()
                comp = session.query(Comparison).filter(Comparison.id == comparison.id).first()
                if comp:
                    comp.data = json.loads(df.to_json())
                    comp.last_updated = datetime.utcnow()
                    session.commit()
            except Exception as e:
                logger.exception(f"Failed to fetch comparison data for ID {comparison.id}")
            finally:
                session.close()
        
        background_tasks.add_task(fetch_comparison_data)
        
        return {
            "id": comparison.id,
            "title": comparison.title,
            "keywords": comparison.keywords,
            "created_at": comparison.created_at.isoformat()
        }
        
    except Exception as e:
        logger.exception("create_comparison_v1 failed")
        raise upstream_error(e)

@router.get("/api/v1/comparisons")
@version(1)
async def list_comparisons_v1(
    request: Request,
    limit: Optional[int] = Query(10, description="Maximum number of comparisons to return"),
    offset: Optional[int] = Query(0, description="Number of comparisons to skip"),
    db: Session = Depends(get_db)
):
    """List all saved comparisons"""
    await check_rate_limit(request)
    
    total = db.query(func.count(Comparison.id)).scalar()
    
    comparisons = db.query(Comparison)\
        .order_by(Comparison.created_at.desc())\
        .offset(offset)\
        .limit(limit)\
        .all()
    
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "results": [
            {
                "id": comp.id,
                "title": comp.title,
                "description": comp.description,
                "keywords": comp.keywords,
                "geo": comp.geo,
                "timeframe": comp.timeframe,
                "cat": comp.cat,
                "last_updated": comp.last_updated.isoformat(),
                "created_at": comp.created_at.isoformat()
            } for comp in comparisons
        ]
    }

@router.get("/api/v1/comparisons/{comparison_id}")
@version(1)
async def get_comparison_v1(
    request: Request,
    comparison_id: int,
    db: Session = Depends(get_db)
):
    """Get a specific comparison by ID"""
    await check_rate_limit(request)
    
    comparison = db.query(Comparison).filter(Comparison.id == comparison_id).first()
    if not comparison:
        raise HTTPException(status_code=404, detail=f"Comparison with ID {comparison_id} not found")
    
    return {
        "id": comparison.id,
        "title": comparison.title,
        "description": comparison.description,
        "keywords": comparison.keywords,
        "geo": comparison.geo,
        "timeframe": comparison.timeframe,
        "cat": comparison.cat,
        "data": comparison.data,
        "last_updated": comparison.last_updated.isoformat(),
        "created_at": comparison.created_at.isoformat()
    }

@router.delete("/api/v1/comparisons/{comparison_id}")
@version(1)
async def delete_comparison_v1(
    request: Request,
    comparison_id: int,
    db: Session = Depends(get_db)
):
    """Delete a specific comparison by ID"""
    await check_rate_limit(request)
    
    comparison = db.query(Comparison).filter(Comparison.id == comparison_id).first()
    if not comparison:
        raise HTTPException(status_code=404, detail=f"Comparison with ID {comparison_id} not found")
    
    db.delete(comparison)
    db.commit()
    
    return {"message": f"Comparison with ID {comparison_id} successfully deleted"}

@router.put("/api/v1/comparisons/{comparison_id}")
@version(1)
async def update_comparison_v1(
    request: Request,
    comparison_id: int,
    data: ComparisonCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Update a specific comparison by ID"""
    await check_rate_limit(request)
    
    comparison = db.query(Comparison).filter(Comparison.id == comparison_id).first()
    if not comparison:
        raise HTTPException(status_code=404, detail=f"Comparison with ID {comparison_id} not found")
    
    # Update comparison fields
    comparison.title = data.title
    comparison.description = data.description
    comparison.keywords = data.keywords
    comparison.geo = data.geo
    comparison.timeframe = data.timeframe
    comparison.cat = data.cat
    
    db.commit()
    
    # Start background task to refresh comparison data
    def refresh_comparison_data():
        try:
            tr = get_trends_client()
            df = tr.interest_over_time(
                data.keywords,
                geo=data.geo,
                cat=data.cat,
                timeframe=data.timeframe
            )
            
            # Update comparison with data
            session = SessionLocal()
            comp = session.query(Comparison).filter(Comparison.id == comparison_id).first()
            if comp:
                comp.data = json.loads(df.to_json())
                comp.last_updated = datetime.utcnow()
                session.commit()
        except Exception as e:
            logger.exception(f"Failed to refresh comparison data for ID {comparison_id}")
        finally:
            session.close()
    
    background_tasks.add_task(refresh_comparison_data)
    
    return {
        "id": comparison.id,
        "title": comparison.title,
        "description": comparison.description,
        "keywords": comparison.keywords,
        "geo": comparison.geo,
        "timeframe": comparison.timeframe,
        "cat": comparison.cat,
        "last_updated": comparison.last_updated.isoformat(),
        "created_at": comparison.created_at.isoformat()
    }


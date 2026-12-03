from app.api.common import *  # noqa: F401,F403
from app.api.common import static_dir

from app.core.runtime import upstream_error

router = APIRouter()


@router.post("/api/v1/export")
@version(1)
async def create_export_v1(
    request: Request,
    data: ExportRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """Create a data export job"""
    await check_rate_limit(request)
    
    # Validate export format
    if data.format not in ["csv", "json", "excel"]:
        raise HTTPException(status_code=400, detail=f"Unsupported export format: {data.format}")
    
    # Validate query type
    if data.query_type not in ["interest_over_time", "interest_by_region", "related_queries", "related_topics"]:
        raise HTTPException(status_code=400, detail=f"Unsupported query type: {data.query_type}")
    
    try:
        # Create export record
        export = DataExport(
            query_type=data.query_type,
            params=data.params,
            format=data.format,
            status="pending"
        )
        db.add(export)
        db.commit()
        db.refresh(export)
        
        # Start background task to process export
        background_tasks.add_task(
            process_export, 
            db=SessionLocal(), 
            export_id=export.id,
            query_type=data.query_type,
            params=data.params,
            format=data.format
        )
        
        return {
            "id": export.id,
            "status": export.status,
            "created_at": export.created_at.isoformat()
        }
        
    except Exception as e:
        logger.exception("create_export_v1 failed")
        raise upstream_error(e)

@router.get("/api/v1/export/{export_id}")
@version(1)
async def get_export_status_v1(
    request: Request,
    export_id: int,
    db: Session = Depends(get_db)
):
    """Get status of a data export job"""
    await check_rate_limit(request)
    
    export = db.query(DataExport).filter(DataExport.id == export_id).first()
    if not export:
        raise HTTPException(status_code=404, detail=f"Export with ID {export_id} not found")
    
    return {
        "id": export.id,
        "query_type": export.query_type,
        "format": export.format,
        "status": export.status,
        "created_at": export.created_at.isoformat(),
        "completed_at": export.completed_at.isoformat() if export.completed_at else None,
        "filename": export.filename if export.status == "completed" else None
    }


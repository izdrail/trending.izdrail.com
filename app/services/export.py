import json
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import logger
from app.core.runtime import get_trends_client
from app.db.legacy_models import DataExport


async def process_export(db: Session, export_id: int, query_type: str, params: dict, format: str):
    """Background task to process data exports"""
    try:
        # Get export record
        export = db.query(DataExport).filter(DataExport.id == export_id).first()
        if not export:
            logger.error(f"Export ID {export_id} not found")
            return
            
        # Update status to processing
        export.status = "processing"
        db.commit()
        
        # Create data directory if it doesn't exist
        data_dir = Path(settings.DATA_DIR)
        data_dir.mkdir(exist_ok=True)
        
        # Initialize trends client
        tr = get_trends_client()
        
        # Execute the appropriate query based on query_type
        if query_type == "interest_over_time":
            data = tr.interest_over_time(
                params.get("keywords", []), 
                geo=params.get("geo"), 
                cat=params.get("cat"),
                timeframe=params.get("timeframe", "now 7-d")
            )
        elif query_type == "interest_by_region":
            data = tr.interest_by_region(
                params.get("keyword", ""), 
                geo=params.get("geo"),
                resolution=params.get("resolution")
            )
        elif query_type == "related_queries":
            data = tr.related_queries(params.get("keyword", ""))
            # Convert to DataFrame for easier export
            data = pd.DataFrame(data)
        elif query_type == "related_topics":
            data = tr.related_topics(params.get("keyword", ""))
            # Convert to DataFrame for easier export
            data = pd.DataFrame(data)
        else:
            raise ValueError(f"Unsupported query type: {query_type}")
        
        # Save to file in specified format
        filename = f"{query_type}_{int(time.time())}"
        filepath = data_dir / f"{filename}.{format}"
        
        if format == "csv":
            if isinstance(data, pd.DataFrame):
                data.to_csv(filepath, index=True)
            else:
                pd.DataFrame(data).to_csv(filepath, index=True)
        elif format == "json":
            if isinstance(data, pd.DataFrame):
                data.to_json(filepath, orient="records")
            else:
                with open(filepath, "w") as f:
                    json.dump(data, f)
        elif format == "excel":
            if isinstance(data, pd.DataFrame):
                data.to_excel(filepath, index=True)
            else:
                pd.DataFrame(data).to_excel(filepath, index=True)
        else:
            raise ValueError(f"Unsupported export format: {format}")
        
        # Update export record
        export.filename = str(filepath)
        export.status = "completed"
        export.completed_at = datetime.utcnow()
        db.commit()
        
        logger.info(f"Export {export_id} completed: {filepath}")
        
    except Exception as e:
        logger.exception(f"Export {export_id} failed")
        try:
            export.status = "failed"
            db.commit()
        except:
            pass

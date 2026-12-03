"""Names shared by the legacy v1 routers (moved verbatim from the old main.py)."""
from fastapi import APIRouter, Query, Depends, HTTPException, Request, status, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from typing import List, Optional, Dict, Any, Union
from trendspy import Trends, BatchPeriod
from sqlalchemy import text
from sqlalchemy.orm import Session
from sqlalchemy.sql import func
from datetime import datetime, timedelta
import json
import os
import time
import uuid
import re
from pathlib import Path
from collections import Counter

import pandas as pd
from textblob import TextBlob
from fastapi_versioning import version

from app.core.config import settings
from app.core.logging import logger
from app.core.runtime import request_cache, cache_key, get_trends_client, check_rate_limit
from app.db.session import get_db, SessionLocal
from app.db.legacy_models import ApiRequest, InterestOverTime, DataExport, Comparison
from app.api.schemas import (
    InterestOverTimeRequest, ComparisonCreate, ExportRequest, ApiVersionInfo, TrendAnalysisResult,
)
from app.services.export import process_export

static_dir = Path("static")
static_dir.mkdir(exist_ok=True)

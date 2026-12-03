from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class InterestOverTimeRequest(BaseModel):
    keywords: List[str] = Field(..., description="List of keywords to analyze")
    geo: Optional[str] = Field(None, description="Geographical location code")
    cat: Optional[str] = Field(None, description="Category ID")
    timeframe: str = Field("now 7-d", description="Timeframe for the data")

class ComparisonCreate(BaseModel):
    title: str = Field(..., description="Title of the comparison")
    description: Optional[str] = Field(None, description="Description of the comparison")
    keywords: List[str] = Field(..., description="Keywords to compare")
    geo: Optional[str] = Field(None, description="Geographical location")
    timeframe: str = Field("now 7-d", description="Timeframe for comparison")
    cat: Optional[str] = Field(None, description="Category ID")

class ExportRequest(BaseModel):
    query_type: str = Field(..., description="Type of query to export (interest_over_time, interest_by_region, etc.)")
    params: Dict[str, Any] = Field(..., description="Parameters for the query")
    format: str = Field("csv", description="Export format (csv, json, excel)")

class ApiVersionInfo(BaseModel):
    version: str
    release_date: str
    changes: List[str]

class TrendAnalysisResult(BaseModel):
    keyword: str
    sentiment: Dict[str, float]
    common_words: List[Dict[str, Any]]
    top_queries_analysis: List[Dict[str, Any]]
    rising_queries_analysis: List[Dict[str, Any]]

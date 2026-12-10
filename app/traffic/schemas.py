"""Pydantic schemas for the traffic section (step 1: websites + sync-job basics)."""
from datetime import datetime
from typing import Optional

from pydantic import BaseModel


class WebsiteIn(BaseModel):
    domain: str
    display_name: Optional[str] = None


class WebsitePatch(BaseModel):
    display_name: Optional[str] = None
    active: Optional[bool] = None
    sync_enabled: Optional[bool] = None


class WebsiteMappingIn(BaseModel):
    gsc: Optional[str] = None
    ga4: Optional[str] = None
    bing: Optional[str] = None
    yandex: Optional[str] = None
    cloudflare: Optional[str] = None


class WebsiteOut(BaseModel):
    id: int
    domain: str
    display_name: str
    active: bool
    sync_enabled: bool
    last_synced_at: Optional[datetime] = None
    created_at: datetime
    mappings: Optional[str] = None  # "gsc: <id> | ga4: <id>" for the Websites table; None when unmapped

    class Config:
        from_attributes = True


class SyncJobOut(BaseModel):
    id: int
    provider: str
    website_id: Optional[int] = None
    date_from: str
    date_to: str
    status: str
    attempts: int
    records_read: int
    records_written: int
    error: Optional[str] = None
    queued_at: datetime
    finished_at: Optional[datetime] = None

    class Config:
        from_attributes = True

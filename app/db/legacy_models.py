from datetime import datetime

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, JSON, String, Text

from app.db.session import Base


class ApiRequest(Base):
    __tablename__ = "api_requests"
    
    id = Column(Integer, primary_key=True, index=True)
    endpoint = Column(String, index=True)
    ip_address = Column(String)
    params = Column(JSON)
    status_code = Column(Integer)
    response_time = Column(Float)  # in seconds
    timestamp = Column(DateTime, default=datetime.utcnow)

class InterestOverTime(Base):
    __tablename__ = "interest_over_time"
    
    id = Column(Integer, primary_key=True, index=True)
    request_id = Column(String, index=True, unique=True)
    keyword = Column(String, index=True)
    geo = Column(String, nullable=True, index=True)
    cat = Column(String, nullable=True, index=True)
    timeframe = Column(String, nullable=True)
    data = Column(JSON)
    timestamp = Column(DateTime, default=datetime.utcnow)

class DataExport(Base):
    __tablename__ = "data_exports"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    query_type = Column(String, index=True)
    params = Column(JSON)
    format = Column(String)
    status = Column(String, index=True)  # pending, processing, completed, failed
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)

class Comparison(Base):
    __tablename__ = "comparisons"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, index=True)
    description = Column(Text, nullable=True)
    keywords = Column(JSON)
    geo = Column(String, nullable=True)
    timeframe = Column(String, nullable=True)
    cat = Column(String, nullable=True)
    data = Column(JSON, nullable=True)
    last_updated = Column(DateTime, default=datetime.utcnow)
    created_at = Column(DateTime, default=datetime.utcnow)


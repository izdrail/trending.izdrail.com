import time
from functools import lru_cache

from cachetools import TTLCache
from fastapi import HTTPException, Request, status
from trendspy import Trends

from app.core.config import settings

# Global cache setup
request_cache = TTLCache(maxsize=settings.CACHE_MAXSIZE, ttl=settings.CACHE_TTL)


@lru_cache(maxsize=1)
def get_trends_client():
    return Trends()


# Rate limiting tracker
rate_limit_tracker = {}

async def check_rate_limit(request: Request):
    client_ip = request.client.host
    current_time = time.time()
    
    # Initialize or cleanup old entries
    if client_ip not in rate_limit_tracker:
        rate_limit_tracker[client_ip] = []
    
    # Remove requests older than the rate limit period
    rate_limit_tracker[client_ip] = [
        timestamp for timestamp in rate_limit_tracker[client_ip]
        if current_time - timestamp < settings.RATE_LIMIT_PERIOD
    ]
    
    # Check if too many requests
    if len(rate_limit_tracker[client_ip]) >= settings.RATE_LIMIT_REQUESTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Maximum {settings.RATE_LIMIT_REQUESTS} requests per {settings.RATE_LIMIT_PERIOD} seconds."
        )
    
    # Add current request timestamp
    rate_limit_tracker[client_ip].append(current_time)


def cache_key(func_name, *args, **kwargs):
    """Generate a cache key for the function with given args and kwargs"""
    key = f"{func_name}:{str(args)}:{str(sorted(kwargs.items()))}"
    return key


def upstream_error(e: Exception) -> HTTPException:
    """Map an upstream (Google) failure to a short client-safe error. Never leaks the upstream URL or payload."""
    if isinstance(e, HTTPException):
        return e
    msg = f"{type(e).__name__} {e}".lower()
    if "429" in msg or "too many requests" in msg or "quota" in msg or "rate limit" in msg:
        return HTTPException(status_code=503, detail="Google Trends is rate limiting this server. Retry later.",
                             headers={"Retry-After": "900"})
    if isinstance(e, (ValueError, TypeError, KeyError)):
        return HTTPException(status_code=502, detail="Unexpected response from the upstream provider.")
    return HTTPException(status_code=502, detail="Upstream provider request failed.")

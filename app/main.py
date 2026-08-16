"""
FastAPI application entrypoint.

This is the only place the calculation engine (app/calculations) is
exposed over HTTP -- the engine itself has no knowledge of FastAPI,
JSON, or the web, matching the "calculation engine independent of any
frontend" requirement carried over from Phase 1/2.

Run with:  uvicorn app.main:app --reload   (from the backend/ directory)
"""

import os
import time
import logging
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.routes import analysis, health

# Set up logging for error tracking
logger = logging.getLogger(__name__)


class InMemoryRateLimiter:
    """Simple in-memory request limiter keyed by client IP."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests_by_ip = defaultdict(deque)

    def allow(self, client_ip: str) -> bool:
        now = time.monotonic()
        bucket = self._requests_by_ip[client_ip]

        while bucket and bucket[0] <= now - self.window_seconds:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            return False

        bucket.append(now)
        return True

    def reset(self):
        self._requests_by_ip.clear()


app = FastAPI(
    title="Structural Beam Analyzer API",
    description=(
        "Educational structural analysis API -- not intended for "
        "professional structural design."
    ),
    version="0.3.0",
)

# CORS origins are configurable so production can allow only its deployed
# frontend. Local Vite origins remain available without an environment file.
_allowed_origins_env = os.environ.get(
    "ALLOWED_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
)
_origins = [origin.strip() for origin in _allowed_origins_env.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.state.rate_limiter = InMemoryRateLimiter(max_requests=60, window_seconds=60)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "unknown"
    if not app.state.rate_limiter.allow(client_ip):
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded. Try again later."},
        )
    return await call_next(request)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catch-all exception handler for unexpected errors.
    
    Logs the full exception for debugging but returns a generic error
    message to the client without exposing stack traces or implementation
    details. The current error handling in routes/analysis.py already
    catches ValueError and converts it to 422 (validation error), so this
    handler should only catch truly unexpected errors.
    """
    logger.exception(
        f"Unexpected error in {request.method} {request.url.path}: {exc}",
        exc_info=exc,
    )
    return JSONResponse(
        status_code=500,
        content={
            "detail": "An internal server error occurred. Please try again later."
        },
    )


app.include_router(health.router)
app.include_router(analysis.router)

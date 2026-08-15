"""
FastAPI application entrypoint.

This is the only place the calculation engine (app/calculations) is
exposed over HTTP -- the engine itself has no knowledge of FastAPI,
JSON, or the web, matching the "calculation engine independent of any
frontend" requirement carried over from Phase 1/2.

Run with:  uvicorn app.main:app --reload   (from the backend/ directory)
"""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import analysis, health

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

app.include_router(health.router)
app.include_router(analysis.router)

"""FastAPI application exposing the EDA pipeline's job routes."""

from __future__ import annotations

import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from ..agent.db import close_pool
from .routes import jobs

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Release the database pool on shutdown."""
    yield
    await close_pool()


def create_app() -> FastAPI:
    """Build the ASGI app. Kept as a factory so tests get an isolated instance."""
    app = FastAPI(
        lifespan=lifespan,
        title="Agentic EDA Pipeline",
        version="1.0.0",
        description=(
            "Automated exploratory data analysis: profile a dataset, plan a "
            "cleaning strategy with an LLM, execute it in a sandbox, validate "
            "the result, and report on it."
        ),
    )

    app.include_router(jobs.router)

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()

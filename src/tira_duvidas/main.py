"""Main FastAPI application for Tira-dúvidas RAG service."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from tira_duvidas.config import settings
from tira_duvidas.api.routes import router as api_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler for startup and shutdown."""
    # Startup: initialize database pool, embedding model, reranker, Langfuse
    # TODO: Initialize connections in later tasks
    yield
    # Shutdown: close connections, flush Langfuse
    # TODO: Cleanup in later tasks


app = FastAPI(
    title="Tira-dúvidas Reforma Tributária",
    description="RAG-based assistant for Brazilian tax reform (IBS/CBS) questions",
    version="0.1.0",
    lifespan=lifespan,
)

# Include API routes
app.include_router(api_router, prefix="/api/v1")


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "tira_duvidas.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
    )

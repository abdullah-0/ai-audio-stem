"""FastAPI wiring for the AI Audio Stem Separation + Enhancement POC.

Wiring only: settings, logging, CORS, static, router mounts, and /health. All
business logic lives in apps/separation/.
"""

import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from apps.separation import service
from apps.separation.jobs import job_manager, model_state
from apps.separation.routes import router as separation_router
from core.config import get_settings
from core.logging import setup_logging

setup_logging()
logger = logging.getLogger(__name__)
settings = get_settings()

settings.data_dir.mkdir(parents=True, exist_ok=True)
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm the model on a daemon thread: the server answers immediately while the
    # ~324 MB weights download + load happen in the background. The upload page polls
    # /api/model/status and stays gated until model_state.ready flips true.
    threading.Thread(
        target=service.prewarm_model, args=(model_state,), name="model-prewarm", daemon=True
    ).start()

    # Reclaim disk: sweep stale/orphaned job dirs now (clears leftovers from a prior run),
    # then on a fixed interval. The stop event lets the loop exit promptly on shutdown.
    cleanup_stop = threading.Event()
    cleanup_thread = threading.Thread(
        target=service.run_cleanup_loop,
        args=(
            settings.data_dir,
            job_manager,
            settings.job_retention_seconds,
            settings.cleanup_interval_minutes * 60.0,
            cleanup_stop,
        ),
        name="job-cleanup",
        daemon=True,
    )
    cleanup_thread.start()
    try:
        yield
    finally:
        cleanup_stop.set()
        cleanup_thread.join(timeout=5.0)


app = FastAPI(
    title="AI Audio Platform - Stem Separation POC",
    description="HT-Demucs + enhancement prototype (job task)",
    lifespan=lifespan,
    # Interactive API docs in local dev only; disabled when APP_ENV is set to anything else.
    docs_url="/docs" if settings.is_local else None,
    redoc_url="/redoc" if settings.is_local else None,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(separation_router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app_env": settings.app_env,
        "jobs_in_memory": job_manager.count(),
        "model_ready": model_state.ready,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="localhost", port=8000, reload=True, workers=1)

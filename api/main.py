"""
SentryID FastAPI Application
==============================
Main application entry point. Manages the pipeline lifecycle via
lifespan events and mounts all routers.

Startup:
    1. Initialize PipelineOrchestrator
    2. Start pipeline in a background thread
    3. Launch WebSocket broadcast loop

Shutdown:
    1. Cancel broadcast task
    2. Stop pipeline orchestrator
    3. Release all resources

Usage:
    uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from api.routes import router as rest_router
from api.ws_handler import broadcast_loop, router as ws_router

logger = logging.getLogger("sentryid.api")

# ── Global State ─────────────────────────────────────────────────────────────
_pipeline = None
_pipeline_thread: Optional[threading.Thread] = None
_broadcast_task: Optional[asyncio.Task] = None


def get_pipeline():
    """Get the active PipelineOrchestrator instance."""
    return _pipeline


def restart_pipeline_fn() -> bool:
    """Stop and restart the pipeline."""
    global _pipeline, _pipeline_thread

    try:
        if _pipeline is not None:
            logger.info("Stopping pipeline for restart...")
            _pipeline.stop()
            if _pipeline_thread and _pipeline_thread.is_alive():
                _pipeline_thread.join(timeout=5.0)

        _pipeline, _pipeline_thread = _create_and_start_pipeline()
        return True
    except Exception as e:
        logger.error("Pipeline restart failed: %s", e)
        return False


def _create_and_start_pipeline():
    """Create and start a new PipelineOrchestrator."""
    from core.pipeline import PipelineConfig, PipelineOrchestrator

    # Build config from environment variables
    source = os.environ.get("SENTRYID_CAMERA_SOURCE", "0")
    try:
        source = int(source)
    except ValueError:
        pass  # Keep as string (RTSP URL)

    config = PipelineConfig(
        source=source,
        camera_id=os.environ.get("SENTRYID_CAMERA_ID", "cam_0"),
        capture_width=int(os.environ.get("SENTRYID_WIDTH", "1280")),
        capture_height=int(os.environ.get("SENTRYID_HEIGHT", "720")),
        capture_fps=int(os.environ.get("SENTRYID_FPS", "30")),
        gallery_dir=os.environ.get("SENTRYID_GALLERY_DIR", "data/gallery"),
        attendance_dir=os.environ.get("SENTRYID_ATTENDANCE_DIR", "data/attendance"),
        enable_recognition=os.environ.get("SENTRYID_RECOGNITION", "true").lower() == "true",
        similarity_threshold=float(os.environ.get("SENTRYID_THRESHOLD", "0.65")),
    )

    pipeline = PipelineOrchestrator(config=config)
    thread = pipeline.run_threaded()

    logger.info(
        "Pipeline started in background thread | source=%s | camera=%s",
        config.source, config.camera_id,
    )

    return pipeline, thread


# ── Lifespan ─────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage pipeline lifecycle.

    Startup: create pipeline → start thread → launch broadcast loop
    Shutdown: cancel broadcast → stop pipeline → cleanup
    """
    global _pipeline, _pipeline_thread, _broadcast_task

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    logger.info("=" * 60)
    logger.info("  SentryID API starting...")
    logger.info("=" * 60)

    # Start pipeline
    try:
        _pipeline, _pipeline_thread = _create_and_start_pipeline()
    except Exception as e:
        logger.error("Pipeline init failed: %s", e)
        logger.warning("API starting without pipeline — limited functionality")
        _pipeline = None

    # Start WebSocket broadcast loop
    _broadcast_task = asyncio.create_task(
        broadcast_loop(get_pipeline, target_fps=15)
    )

    logger.info("SentryID API ready — http://0.0.0.0:8000")

    yield  # ── App is running ──

    # Shutdown
    logger.info("Shutting down SentryID API...")

    # Cancel broadcast
    if _broadcast_task:
        _broadcast_task.cancel()
        try:
            await _broadcast_task
        except asyncio.CancelledError:
            pass

    # Stop pipeline
    if _pipeline:
        _pipeline.stop()
        if _pipeline_thread and _pipeline_thread.is_alive():
            _pipeline_thread.join(timeout=5.0)

    logger.info("SentryID API shutdown complete")


# ── FastAPI App ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="SentryID API",
    description=(
        "Real-time face recognition and attendance API. "
        "Provides WebSocket streaming for live telemetry and "
        "annotated video, plus REST endpoints for attendance, "
        "gallery management, and system control."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",    # Vite dev server
        "http://localhost:3000",    # React dev server
        "http://127.0.0.1:5173",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ──────────────────────────────────────────────────────────────────
app.include_router(ws_router, tags=["WebSocket"])
app.include_router(rest_router)

# ── Static Files ─────────────────────────────────────────────────────────────
# Create static dir if needed
os.makedirs("api/static", exist_ok=True)
app.mount("/static", StaticFiles(directory="api/static"), name="static")


# ── Root ─────────────────────────────────────────────────────────────────────
@app.get("/", tags=["Root"])
async def root():
    """API root — returns basic info and available endpoints."""
    return {
        "name": "SentryID API",
        "version": "1.0.0",
        "status": "running" if _pipeline and _pipeline.is_running else "no_pipeline",
        "docs": "/docs",
        "endpoints": {
            "websocket": {
                "telemetry": "/ws/stream",
                "video": "/ws/video",
            },
            "rest": {
                "health": "/api/system/health",
                "attendance_today": "/api/attendance/today",
                "attendance_export": "/api/attendance/export",
                "gallery": "/api/gallery",
                "restart": "/api/system/restart",
            },
        },
    }


# ── MJPEG Fallback Stream ───────────────────────────────────────────────────
@app.get("/api/video/mjpeg", tags=["Video"])
async def mjpeg_stream():
    """
    MJPEG stream endpoint (HTTP fallback for browsers without WebSocket).

    Returns a multipart/x-mixed-replace response with JPEG frames.
    """
    from fastapi.responses import StreamingResponse
    import cv2

    async def generate():
        while True:
            if _pipeline is None or not _pipeline.is_running:
                await asyncio.sleep(0.5)
                continue

            result = _pipeline.get_result_nowait()
            if result is None:
                await asyncio.sleep(0.033)
                continue

            from api.ws_handler import annotate_and_encode
            jpeg_bytes = annotate_and_encode(result, jpeg_quality=60)

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + jpeg_bytes +
                b"\r\n"
            )

            await asyncio.sleep(0.033)  # ~30fps cap

    return StreamingResponse(
        generate(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )

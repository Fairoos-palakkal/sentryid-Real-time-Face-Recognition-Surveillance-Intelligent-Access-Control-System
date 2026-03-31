"""
SentryID REST API Routes
==========================
FastAPI router for attendance, gallery, and system management endpoints.

Routes:
    GET  /api/attendance/today    → Today's attendance as JSON
    GET  /api/attendance/export   → Download attendance CSV
    GET  /api/gallery             → List enrolled persons
    DELETE /api/gallery/{name}    → Remove person from gallery
    POST /api/system/restart      → Restart pipeline
    GET  /api/system/health       → System health + stats
"""

import logging
import time
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from api.schemas import (
    AttendanceRecord,
    AttendanceResponse,
    GalleryDeleteResponse,
    GalleryPerson,
    GalleryResponse,
    HealthResponse,
    RestartResponse,
)

logger = logging.getLogger("sentryid.routes")

router = APIRouter()


# ── Helper: Get Pipeline ────────────────────────────────────────────────────
def _get_pipeline():
    """Get the active PipelineOrchestrator from the app state."""
    from api.main import get_pipeline
    pipeline = get_pipeline()
    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Pipeline not initialized",
        )
    return pipeline


# ═════════════════════════════════════════════════════════════════════════════
# Attendance Endpoints
# ═════════════════════════════════════════════════════════════════════════════
@router.get(
    "/api/attendance/today",
    response_model=AttendanceResponse,
    tags=["Attendance"],
    summary="Get today's attendance records",
)
async def get_attendance_today():
    """Return all attendance records for today as JSON."""
    pipeline = _get_pipeline()

    date_str = time.strftime("%Y-%m-%d")
    records = []

    if pipeline.state_machine:
        raw = pipeline.state_machine.get_daily_attendance(date_str)
        records = [AttendanceRecord(**r) for r in raw]

    return AttendanceResponse(
        date=date_str,
        records=records,
        total=len(records),
    )


@router.get(
    "/api/attendance/{date}",
    response_model=AttendanceResponse,
    tags=["Attendance"],
    summary="Get attendance for a specific date",
)
async def get_attendance_by_date(date: str):
    """
    Return attendance records for a specific date.

    Date format: YYYY-MM-DD
    """
    pipeline = _get_pipeline()
    records = []

    if pipeline.state_machine:
        raw = pipeline.state_machine.get_daily_attendance(date)
        records = [AttendanceRecord(**r) for r in raw]

    return AttendanceResponse(
        date=date,
        records=records,
        total=len(records),
    )


@router.get(
    "/api/attendance/export",
    tags=["Attendance"],
    summary="Download today's attendance CSV",
)
async def export_attendance_csv(
    date: Optional[str] = Query(
        None, description="Date in YYYY-MM-DD format (defaults to today)"
    ),
):
    """Download attendance CSV file for the given date."""
    if date is None:
        date = time.strftime("%Y-%m-%d")

    csv_path = Path("data/attendance") / f"attendance_{date}.csv"

    if not csv_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"No attendance file for date: {date}",
        )

    return FileResponse(
        path=str(csv_path),
        media_type="text/csv",
        filename=f"attendance_{date}.csv",
    )


# ═════════════════════════════════════════════════════════════════════════════
# Gallery Endpoints
# ═════════════════════════════════════════════════════════════════════════════
@router.get(
    "/api/gallery",
    response_model=GalleryResponse,
    tags=["Gallery"],
    summary="List all enrolled persons",
)
async def list_gallery():
    """Return all enrolled persons with their metadata."""
    pipeline = _get_pipeline()

    persons = []
    if pipeline.gallery:
        for name in pipeline.gallery.person_names:
            entry = pipeline.gallery.get_entry(name)
            persons.append(GalleryPerson(
                name=name,
                person_id=entry.person_id if entry else "",
                num_samples=entry.num_samples if entry else 0,
                enrolled_at=entry.enrolled_at if entry else "",
            ))

    return GalleryResponse(
        persons=persons,
        total=len(persons),
    )


@router.delete(
    "/api/gallery/{name}",
    response_model=GalleryDeleteResponse,
    tags=["Gallery"],
    summary="Remove a person from the gallery",
)
async def delete_gallery_person(name: str):
    """Remove a person from the recognition gallery."""
    pipeline = _get_pipeline()

    if not pipeline.gallery:
        raise HTTPException(status_code=503, detail="Gallery not available")

    success = pipeline.gallery.remove_person(name)

    if not success:
        raise HTTPException(
            status_code=404,
            detail=f"Person '{name}' not found in gallery",
        )

    return GalleryDeleteResponse(
        success=True,
        name=name,
        message=f"'{name}' removed from gallery. {pipeline.gallery.num_persons} persons remain.",
    )


# ═════════════════════════════════════════════════════════════════════════════
# System Endpoints
# ═════════════════════════════════════════════════════════════════════════════
@router.get(
    "/api/system/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="System health and performance stats",
)
async def system_health():
    """
    Returns pipeline status, performance metrics, and system information.
    """
    try:
        from api.main import get_pipeline
        pipeline = get_pipeline()
    except Exception:
        pipeline = None

    if pipeline is None:
        return HealthResponse(
            status="not_initialized",
            pipeline_running=False,
        )

    # Hardware info
    try:
        from config.hardware import get_hardware_config
        hw = get_hardware_config()
        provider = hw.providers[0] if hw.providers else "CPUExecutionProvider"
        platform = hw.platform
    except Exception:
        provider = "CPUExecutionProvider"
        platform = "unknown"

    # Stats
    stats = pipeline.stats

    # Gallery
    gallery_count = pipeline.gallery.num_persons if pipeline.gallery else 0

    # Attendance today
    attendance_today = 0
    if pipeline.state_machine:
        today = time.strftime("%Y-%m-%d")
        attendance_today = len(pipeline.state_machine.get_daily_attendance(today))

    # Model paths
    det_model = ""
    rec_model = ""
    if pipeline.detector:
        det_model = str(getattr(pipeline.detector, '_model_path', ''))
    if pipeline.recognizer:
        rec_model = str(getattr(pipeline.recognizer, '_model_path', ''))

    return HealthResponse(
        status="running" if pipeline.is_running else "stopped",
        uptime_seconds=round(stats.uptime_seconds, 1),
        frames_processed=stats.frames_processed,
        fps=round(stats.avg_fps, 1),
        latency_ms=round(stats.avg_inference_ms + stats.avg_tracking_ms + stats.avg_recognition_ms, 1),
        provider=provider,
        platform=platform,
        gallery_persons=gallery_count,
        attendance_today=attendance_today,
        pipeline_running=pipeline.is_running,
        detection_model=det_model,
        recognition_model=rec_model,
    )


@router.post(
    "/api/system/restart",
    response_model=RestartResponse,
    tags=["System"],
    summary="Restart the pipeline",
)
async def restart_pipeline():
    """Stop and restart the pipeline orchestrator."""
    try:
        from api.main import get_pipeline, restart_pipeline_fn
        success = restart_pipeline_fn()

        return RestartResponse(
            success=success,
            message="Pipeline restarted successfully" if success else "Restart failed",
        )
    except Exception as e:
        logger.error("Pipeline restart failed: %s", e)
        return RestartResponse(
            success=False,
            message=f"Restart failed: {str(e)}",
        )

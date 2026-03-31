"""
SentryID API — Pydantic v2 Schemas
=====================================
Request/response models for all API endpoints and WebSocket payloads.
"""

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────────
class IdentityStateEnum(str, Enum):
    """Mirror of core.state_machine.IdentityStatus for API serialization."""
    PENDING = "PENDING"
    VERIFYING = "VERIFYING"
    LOCKED = "LOCKED"
    UNKNOWN = "UNKNOWN"


# ── Track & Identity ────────────────────────────────────────────────────────
class TrackInfo(BaseModel):
    """Single tracked individual with identity state."""
    track_id: int = Field(..., description="Unique ByteTrack ID")
    bbox: List[float] = Field(..., description="Bounding box [x1, y1, x2, y2]")
    identity: str = Field(default="Scanning...", description="Resolved identity or status")
    state: IdentityStateEnum = Field(default=IdentityStateEnum.PENDING)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    attendance_marked: bool = Field(default=False)
    color: str = Field(default="#FFD700", description="UI color hex for this state")

    model_config = {"json_schema_extra": {
        "example": {
            "track_id": 1,
            "bbox": [120.5, 80.2, 260.1, 280.7],
            "identity": "Alice",
            "state": "LOCKED",
            "confidence": 0.892,
            "attendance_marked": True,
            "color": "#00FF7F",
        }
    }}


# ── System Metrics ──────────────────────────────────────────────────────────
class SystemMetrics(BaseModel):
    """Real-time system performance metrics."""
    cpu_percent: float = Field(default=0.0, description="CPU usage percentage")
    ram_mb: float = Field(default=0.0, description="RAM usage in MB")
    provider: str = Field(default="CPUExecutionProvider", description="Active ONNX provider")
    platform: str = Field(default="cpu_only")
    gpu_name: Optional[str] = Field(default=None)


# ── WebSocket Stream Payload ────────────────────────────────────────────────
class StreamPayload(BaseModel):
    """JSON payload broadcast to all WebSocket clients each frame."""
    timestamp: float = Field(..., description="Unix timestamp")
    fps: float = Field(default=0.0, description="Rolling FPS")
    latency_ms: float = Field(default=0.0, description="End-to-end frame latency")
    detection_ms: float = Field(default=0.0, description="Detection inference time")
    recognition_ms: float = Field(default=0.0, description="Recognition inference time")
    frame_id: int = Field(default=0)
    tracks: List[TrackInfo] = Field(default_factory=list)
    system: SystemMetrics = Field(default_factory=SystemMetrics)
    active_tracks: int = Field(default=0)
    locked_count: int = Field(default=0)
    attendance_total: int = Field(default=0)

    model_config = {"json_schema_extra": {
        "example": {
            "timestamp": 1711828800.0,
            "fps": 24.5,
            "latency_ms": 42.3,
            "detection_ms": 28.1,
            "recognition_ms": 8.5,
            "frame_id": 1042,
            "tracks": [],
            "system": {
                "cpu_percent": 35.2,
                "ram_mb": 512.4,
                "provider": "CoreMLExecutionProvider",
                "platform": "apple_silicon",
            },
            "active_tracks": 3,
            "locked_count": 2,
            "attendance_total": 15,
        }
    }}


# ── Attendance ──────────────────────────────────────────────────────────────
class AttendanceRecord(BaseModel):
    """Single attendance log entry."""
    Name: str
    Person_ID: str = ""
    Track_ID: str = ""
    Timestamp: str = ""
    Camera_ID: str = ""
    Confidence: str = ""


class AttendanceResponse(BaseModel):
    """Response for attendance endpoints."""
    date: str
    records: List[AttendanceRecord]
    total: int


# ── Gallery ─────────────────────────────────────────────────────────────────
class GalleryPerson(BaseModel):
    """Enrolled person in the gallery."""
    name: str
    person_id: str = ""
    num_samples: int = 0
    enrolled_at: str = ""


class GalleryResponse(BaseModel):
    """Response for gallery list endpoint."""
    persons: List[GalleryPerson]
    total: int


class GalleryDeleteResponse(BaseModel):
    """Response for gallery delete endpoint."""
    success: bool
    name: str
    message: str


# ── System Health ───────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    """Response for system health endpoint."""
    status: str = "ok"
    uptime_seconds: float = 0.0
    frames_processed: int = 0
    fps: float = 0.0
    latency_ms: float = 0.0
    provider: str = ""
    platform: str = ""
    gallery_persons: int = 0
    attendance_today: int = 0
    pipeline_running: bool = False
    detection_model: str = ""
    recognition_model: str = ""


class RestartResponse(BaseModel):
    """Response for pipeline restart endpoint."""
    success: bool
    message: str

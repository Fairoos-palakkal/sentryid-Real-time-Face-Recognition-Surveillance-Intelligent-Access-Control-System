"""
SentryID WebSocket Handler
============================
Real-time streaming via WebSocket for live telemetry (JSON) and
annotated video (MJPEG).

Endpoints:
    /ws/stream  — JSON telemetry (tracks, fps, system metrics)
    /ws/video   — MJPEG-annotated video frames

Architecture:
    PipelineOrchestrator → ConnectionManager → WebSocket clients
"""

import asyncio
import logging
import time
from typing import Dict, List, Optional, Set

import cv2
import numpy as np

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from api.annotator import FrameAnnotator
from api.schemas import (
    IdentityStateEnum,
    StreamPayload,
    SystemMetrics,
    TrackInfo,
)

logger = logging.getLogger("sentryid.ws")

router = APIRouter()


# ── Connection Manager ───────────────────────────────────────────────────────
class ConnectionManager:
    """
    Manages WebSocket client connections with separate pools for
    JSON telemetry and MJPEG video streams.
    """

    def __init__(self) -> None:
        self._telemetry_clients: Set[WebSocket] = set()
        self._video_clients: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect_telemetry(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._telemetry_clients.add(ws)
        logger.info(
            "Telemetry client connected. Total: %d",
            len(self._telemetry_clients),
        )

    async def connect_video(self, ws: WebSocket) -> None:
        await ws.accept()
        async with self._lock:
            self._video_clients.add(ws)
        logger.info(
            "Video client connected. Total: %d",
            len(self._video_clients),
        )

    async def disconnect_telemetry(self, ws: WebSocket) -> None:
        async with self._lock:
            self._telemetry_clients.discard(ws)
        logger.info(
            "Telemetry client disconnected. Remaining: %d",
            len(self._telemetry_clients),
        )

    async def disconnect_video(self, ws: WebSocket) -> None:
        async with self._lock:
            self._video_clients.discard(ws)
        logger.info(
            "Video client disconnected. Remaining: %d",
            len(self._video_clients),
        )

    async def broadcast_telemetry(self, payload: dict) -> None:
        """Broadcast JSON payload to all telemetry clients."""
        async with self._lock:
            dead = []
            for ws in self._telemetry_clients:
                try:
                    await ws.send_json(payload)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._telemetry_clients.discard(ws)

    async def broadcast_video_frame(self, jpeg_bytes: bytes) -> None:
        """Broadcast JPEG frame bytes to all video clients."""
        async with self._lock:
            dead = []
            for ws in self._video_clients:
                try:
                    await ws.send_bytes(jpeg_bytes)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self._video_clients.discard(ws)

    @property
    def telemetry_count(self) -> int:
        return len(self._telemetry_clients)

    @property
    def video_count(self) -> int:
        return len(self._video_clients)

    @property
    def total_clients(self) -> int:
        return self.telemetry_count + self.video_count


# ── Global Instances ─────────────────────────────────────────────────────────
manager = ConnectionManager()
annotator = FrameAnnotator()


# ── System Metrics Helper ────────────────────────────────────────────────────
def _get_system_metrics() -> dict:
    """Get current system metrics (CPU, RAM, provider)."""
    try:
        import psutil
        process = psutil.Process()
        cpu_percent = process.cpu_percent(interval=None)
        ram_mb = process.memory_info().rss / (1024 * 1024)
    except ImportError:
        cpu_percent = 0.0
        ram_mb = 0.0
    except Exception:
        cpu_percent = 0.0
        ram_mb = 0.0

    try:
        from config.hardware import get_hardware_config
        hw = get_hardware_config()
        provider = hw.providers[0] if hw.providers else "CPUExecutionProvider"
        platform = hw.platform
    except Exception:
        provider = "CPUExecutionProvider"
        platform = "cpu_only"

    return {
        "cpu_percent": round(cpu_percent, 1),
        "ram_mb": round(ram_mb, 1),
        "provider": provider,
        "platform": platform,
    }


# ── Build Stream Payload ────────────────────────────────────────────────────
def build_stream_payload(result) -> dict:
    """
    Convert a PipelineResult into a StreamPayload dict.

    Parameters
    ----------
    result : PipelineResult from core.pipeline
    """
    tracks = []
    for info in result.display_tracks:
        tracks.append({
            "track_id": info["track_id"],
            "bbox": info["bbox"],
            "identity": info.get("name", "Scanning..."),
            "state": info.get("state", "PENDING"),
            "confidence": info.get("confidence", 0.0),
            "attendance_marked": info.get("attendance_marked", False),
            "color": info.get("color", "#FFD700"),
        })

    system = _get_system_metrics()

    # Get attendance total from state machine if available
    attendance_total = 0
    try:
        from api.main import get_pipeline
        pipeline = get_pipeline()
        if pipeline and pipeline.state_machine:
            attendance_total = pipeline.state_machine.total_attendance_marks
    except Exception:
        pass

    payload = {
        "timestamp": result.timestamp,
        "fps": round(result.fps, 1),
        "latency_ms": round(result.frame_ms, 1),
        "detection_ms": round(result.inference_ms, 1),
        "recognition_ms": round(result.recognition_ms, 1),
        "frame_id": result.frame_id,
        "tracks": tracks,
        "system": system,
        "active_tracks": len(result.tracks),
        "locked_count": result.identities_locked,
        "attendance_total": attendance_total,
    }

    return payload


# ── Annotate & Encode Frame ─────────────────────────────────────────────────
def annotate_and_encode(result, jpeg_quality: int = 70) -> bytes:
    """
    Annotate a pipeline result frame and encode as JPEG.

    Parameters
    ----------
    result : PipelineResult
    jpeg_quality : int
        JPEG compression quality (0-100).

    Returns
    -------
    bytes
        JPEG-encoded annotated frame.
    """
    frame = result.frame.copy()

    # Get provider for HUD
    system = _get_system_metrics()
    provider = system.get("provider", "")

    # Annotate
    annotator.annotate_frame(
        frame,
        display_tracks=result.display_tracks,
        identity_states=result.identity_states,
        fps=result.fps,
        latency_ms=result.frame_ms,
        detection_ms=result.inference_ms,
        recognition_ms=result.recognition_ms,
        provider=provider,
        active_tracks=len(result.tracks),
        locked_count=result.identities_locked,
        attendance_total=0,
    )

    # Cleanup stale trails
    active_ids = [t.track_id for t in result.tracks]
    annotator.cleanup_stale_trails(active_ids)

    # Encode to JPEG
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
    _, buffer = cv2.imencode(".jpg", frame, encode_params)
    return buffer.tobytes()


# ── WebSocket Endpoints ─────────────────────────────────────────────────────
@router.websocket("/ws/stream")
async def websocket_telemetry(websocket: WebSocket):
    """
    JSON telemetry stream.

    Sends a StreamPayload JSON object for each processed frame.
    """
    await manager.connect_telemetry(websocket)
    try:
        while True:
            # Keep connection alive — wait for any client message
            # (ping/pong or close)
            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(), timeout=30.0
                )
                # Client can send "ping" to keep alive
                if data == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                # Send a heartbeat
                await websocket.send_json({"type": "heartbeat", "ts": time.time()})
            except WebSocketDisconnect:
                break
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error("Telemetry WebSocket error: %s", e)
    finally:
        await manager.disconnect_telemetry(websocket)


@router.websocket("/ws/video")
async def websocket_video(websocket: WebSocket):
    """
    MJPEG video stream via WebSocket.

    Sends binary JPEG frames for real-time video playback.
    """
    await manager.connect_video(websocket)
    try:
        while True:
            try:
                data = await asyncio.wait_for(
                    websocket.receive_text(), timeout=30.0
                )
                if data == "ping":
                    await websocket.send_text("pong")
            except asyncio.TimeoutError:
                await websocket.send_text("heartbeat")
            except WebSocketDisconnect:
                break
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.error("Video WebSocket error: %s", e)
    finally:
        await manager.disconnect_video(websocket)


# ── Broadcast Loop ──────────────────────────────────────────────────────────
async def broadcast_loop(get_pipeline_fn, target_fps: int = 15):
    """
    Background task that pulls pipeline results and broadcasts
    to all connected WebSocket clients.

    Parameters
    ----------
    get_pipeline_fn : callable
        Returns the PipelineOrchestrator instance.
    target_fps : int
        Target broadcast rate (Hz).
    """
    interval = 1.0 / target_fps
    logger.info("WebSocket broadcast loop started (target=%d fps)", target_fps)

    while True:
        try:
            pipeline = get_pipeline_fn()
            if pipeline is None or not pipeline.is_running:
                await asyncio.sleep(0.5)
                continue

            if manager.total_clients == 0:
                await asyncio.sleep(0.1)
                continue

            result = pipeline.get_result_nowait()
            if result is None:
                await asyncio.sleep(interval / 2)
                continue

            # Build and broadcast telemetry
            if manager.telemetry_count > 0:
                payload = build_stream_payload(result)
                await manager.broadcast_telemetry(payload)

            # Annotate and broadcast video
            if manager.video_count > 0:
                jpeg_bytes = annotate_and_encode(result)
                await manager.broadcast_video_frame(jpeg_bytes)

            await asyncio.sleep(interval)

        except asyncio.CancelledError:
            logger.info("Broadcast loop cancelled")
            break
        except Exception as e:
            logger.error("Broadcast loop error: %s", e)
            await asyncio.sleep(1.0)

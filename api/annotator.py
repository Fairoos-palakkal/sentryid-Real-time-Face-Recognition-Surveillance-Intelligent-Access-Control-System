"""
SentryID Frame Annotator
==========================
Centralized OpenCV drawing logic for rendering bounding boxes,
identity labels, motion trails, and telemetry HUD onto video frames.

Colors:
    LOCKED   = #00FF41 (matrix green)
    VERIFYING = #FFD700 (gold)
    UNKNOWN  = #FF3131 (red)
    PENDING  = #00BFFF (sky blue)
"""

import time
from collections import defaultdict, deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.state_machine import IdentityState, IdentityStatus


# ── Color Palette (BGR for OpenCV) ───────────────────────────────────────────
COLORS = {
    IdentityStatus.LOCKED: (65, 255, 0),       # #00FF41 — matrix green
    IdentityStatus.VERIFYING: (0, 215, 255),    # #FFD700 — gold
    IdentityStatus.UNKNOWN: (49, 49, 255),      # #FF3131 — red
    IdentityStatus.PENDING: (255, 191, 0),      # #00BFFF — sky blue
}

# Fallback color
DEFAULT_COLOR = (255, 255, 255)

# HUD colors
HUD_BG = (15, 15, 15)
HUD_TEXT = (0, 255, 200)       # Cyan-ish green
HUD_DIM = (120, 120, 120)
HUD_ACCENT = (0, 200, 255)    # Orange-yellow

# Motion trail
TRAIL_MAX_LEN = 20

# Font
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_MONO = cv2.FONT_HERSHEY_PLAIN


# ── Frame Annotator ──────────────────────────────────────────────────────────
class FrameAnnotator:
    """
    Draws bounding boxes, identity labels, motion trails, and a telemetry
    HUD onto video frames for MJPEG streaming.

    Usage:
        annotator = FrameAnnotator()
        frame = annotator.draw_tracks(frame, tracks, identity_states)
        frame = annotator.draw_hud(frame, fps=24.5, latency_ms=42.0)
    """

    def __init__(self, trail_length: int = TRAIL_MAX_LEN) -> None:
        self._trail_length = trail_length
        # track_id → deque of (cx, cy) centers
        self._trails: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=trail_length)
        )

    # ── Main Draw Methods ────────────────────────────────────────────────
    def draw_tracks(
        self,
        frame: np.ndarray,
        identity_states: List[IdentityState],
        display_tracks: Optional[List[dict]] = None,
    ) -> np.ndarray:
        """
        Draw bounding boxes, labels, and motion trails for all tracks.

        Parameters
        ----------
        frame : np.ndarray
            BGR frame to annotate.
        identity_states : list of IdentityState
        display_tracks : list of dict, optional
            Pre-computed display info from PipelineResult.display_tracks.

        Returns
        -------
        np.ndarray
            Annotated frame.
        """
        if display_tracks:
            for info in display_tracks:
                state_enum = IdentityStatus(info.get("state", "PENDING"))
                color = COLORS.get(state_enum, DEFAULT_COLOR)
                bbox = info["bbox"]
                track_id = info["track_id"]
                name = info.get("name", "?")
                conf = info.get("confidence", 0.0)
                marked = info.get("attendance_marked", False)

                self._draw_single_track(
                    frame, bbox, track_id, name, conf,
                    state_enum, color, marked,
                )
        else:
            for state in identity_states:
                color = COLORS.get(state.state, DEFAULT_COLOR)
                # We need bbox from somewhere — skip if not available
                pass

        return frame

    def _draw_single_track(
        self,
        frame: np.ndarray,
        bbox: List[float],
        track_id: int,
        name: str,
        confidence: float,
        state: IdentityStatus,
        color: Tuple[int, int, int],
        attendance_marked: bool,
    ) -> None:
        """Draw a single tracked individual with box, label, and trail."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]

        # Clamp to frame
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w - 1))
        y2 = max(0, min(y2, h - 1))

        # ── Bounding Box ─────────────────────────────────────────────
        thickness = 2 if state == IdentityStatus.LOCKED else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Corner accents
        corner_len = min(20, (x2 - x1) // 3, (y2 - y1) // 3)
        corner_t = 3
        # Top-left
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, corner_t)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, corner_t)
        # Top-right
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, corner_t)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, corner_t)
        # Bottom-left
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, corner_t)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, corner_t)
        # Bottom-right
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, corner_t)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, corner_t)

        # ── Label Background ─────────────────────────────────────────
        label = f"T{track_id} {name}"
        if confidence > 0:
            label += f" {confidence:.0%}"
        if attendance_marked:
            label += " ✓"

        (lw, lh), baseline = cv2.getTextSize(label, FONT, 0.5, 1)
        label_y = max(y1 - 8, lh + 4)
        label_x = x1

        # Semi-transparent label background
        overlay = frame.copy()
        cv2.rectangle(
            overlay,
            (label_x - 1, label_y - lh - 4),
            (label_x + lw + 4, label_y + baseline + 2),
            HUD_BG, -1,
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Label text
        cv2.putText(frame, label, (label_x + 2, label_y), FONT, 0.5, color, 1)

        # ── State indicator dot ──────────────────────────────────────
        dot_x = x2 - 8
        dot_y = y1 + 8
        cv2.circle(frame, (dot_x, dot_y), 5, color, -1)
        cv2.circle(frame, (dot_x, dot_y), 5, (255, 255, 255), 1)

        # ── Motion Trail ─────────────────────────────────────────────
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        self._trails[track_id].append((cx, cy))
        self._draw_trail(frame, track_id, color)

    def _draw_trail(
        self,
        frame: np.ndarray,
        track_id: int,
        color: Tuple[int, int, int],
    ) -> None:
        """Draw motion trail with fading opacity."""
        trail = self._trails.get(track_id)
        if trail is None or len(trail) < 2:
            return

        points = list(trail)
        n = len(points)

        for i in range(1, n):
            # Fade: older points are more transparent
            alpha = i / n
            fade_color = tuple(int(c * alpha) for c in color)
            thickness = max(1, int(2 * alpha))

            pt1 = points[i - 1]
            pt2 = points[i]
            cv2.line(frame, pt1, pt2, fade_color, thickness, cv2.LINE_AA)

    # ── Telemetry HUD ────────────────────────────────────────────────────
    def draw_hud(
        self,
        frame: np.ndarray,
        fps: float = 0.0,
        latency_ms: float = 0.0,
        detection_ms: float = 0.0,
        recognition_ms: float = 0.0,
        provider: str = "",
        active_tracks: int = 0,
        locked_count: int = 0,
        attendance_total: int = 0,
    ) -> np.ndarray:
        """
        Draw telemetry HUD overlay (top-left corner).

        Shows: FPS, Latency, Provider, Time, Tracks, Attendance
        """
        h, w = frame.shape[:2]
        hud_w = 280
        hud_h = 180

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (8, 8), (8 + hud_w, 8 + hud_h), HUD_BG, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Border
        cv2.rectangle(frame, (8, 8), (8 + hud_w, 8 + hud_h), HUD_TEXT, 1)

        x0, y0 = 18, 28
        line_h = 22

        # Title
        cv2.putText(frame, "SENTRYID", (x0, y0), FONT, 0.6, HUD_TEXT, 2)
        current_time = time.strftime("%H:%M:%S")
        cv2.putText(frame, current_time, (x0 + 160, y0), FONT, 0.5, HUD_DIM, 1)

        # Separator
        y0 += 8
        cv2.line(frame, (x0, y0), (x0 + hud_w - 20, y0), HUD_DIM, 1)

        # Metrics
        y = y0 + line_h

        # FPS with color coding
        fps_color = HUD_TEXT if fps >= 15 else HUD_ACCENT if fps >= 10 else (0, 0, 255)
        cv2.putText(frame, f"FPS:", (x0, y), FONT, 0.45, HUD_DIM, 1)
        cv2.putText(frame, f"{fps:.1f}", (x0 + 60, y), FONT, 0.5, fps_color, 1)

        # Latency
        cv2.putText(frame, f"LAT:", (x0 + 130, y), FONT, 0.45, HUD_DIM, 1)
        lat_color = HUD_TEXT if latency_ms < 120 else (0, 0, 255)
        cv2.putText(frame, f"{latency_ms:.0f}ms", (x0 + 180, y), FONT, 0.5, lat_color, 1)

        y += line_h

        # Detection / Recognition
        cv2.putText(frame, f"DET:", (x0, y), FONT, 0.45, HUD_DIM, 1)
        cv2.putText(frame, f"{detection_ms:.0f}ms", (x0 + 60, y), FONT, 0.45, HUD_TEXT, 1)
        cv2.putText(frame, f"REC:", (x0 + 130, y), FONT, 0.45, HUD_DIM, 1)
        cv2.putText(frame, f"{recognition_ms:.0f}ms", (x0 + 180, y), FONT, 0.45, HUD_TEXT, 1)

        y += line_h

        # Provider
        short_provider = provider.replace("ExecutionProvider", "")
        cv2.putText(frame, f"EP:", (x0, y), FONT, 0.45, HUD_DIM, 1)
        cv2.putText(frame, short_provider, (x0 + 60, y), FONT, 0.45, HUD_ACCENT, 1)

        y += line_h

        # Tracks
        cv2.putText(frame, f"TRACKS:", (x0, y), FONT, 0.45, HUD_DIM, 1)
        cv2.putText(frame, f"{active_tracks}", (x0 + 90, y), FONT, 0.5, HUD_TEXT, 1)
        cv2.putText(frame, f"LOCKED:", (x0 + 130, y), FONT, 0.45, HUD_DIM, 1)
        locked_color = COLORS[IdentityStatus.LOCKED] if locked_count > 0 else HUD_DIM
        cv2.putText(frame, f"{locked_count}", (x0 + 220, y), FONT, 0.5, locked_color, 1)

        y += line_h

        # Attendance
        cv2.putText(frame, f"ATTENDANCE:", (x0, y), FONT, 0.45, HUD_DIM, 1)
        cv2.putText(frame, f"{attendance_total}", (x0 + 130, y), FONT, 0.5, HUD_ACCENT, 1)

        return frame

    # ── Full Annotation ──────────────────────────────────────────────────
    def annotate_frame(
        self,
        frame: np.ndarray,
        display_tracks: List[dict],
        identity_states: List[IdentityState],
        fps: float = 0.0,
        latency_ms: float = 0.0,
        detection_ms: float = 0.0,
        recognition_ms: float = 0.0,
        provider: str = "",
        active_tracks: int = 0,
        locked_count: int = 0,
        attendance_total: int = 0,
    ) -> np.ndarray:
        """
        Full annotation: tracks + HUD in one call.

        Returns the annotated frame (modification is in-place).
        """
        self.draw_tracks(frame, identity_states, display_tracks)
        self.draw_hud(
            frame,
            fps=fps,
            latency_ms=latency_ms,
            detection_ms=detection_ms,
            recognition_ms=recognition_ms,
            provider=provider,
            active_tracks=active_tracks,
            locked_count=locked_count,
            attendance_total=attendance_total,
        )
        return frame

    def cleanup_stale_trails(self, active_track_ids: List[int]) -> None:
        """Remove trails for tracks that no longer exist."""
        stale = [tid for tid in self._trails if tid not in active_track_ids]
        for tid in stale:
            del self._trails[tid]

"""
SentryID Identity State Machine
=================================
Core logic for identity lifecycle management. Manages per-track identity
states (PENDING → VERIFYING → LOCKED / UNKNOWN) and enforces attendance
rules (5-frame persistence, 1-hour cooldown).

Architecture:
    ByteTracker (tracks) → [IdentityStateMachine] → Attendance CSV
                          ↳ ArcFace (triggered)
                          ↳ FAISS Gallery (search)

State Transitions:
    PENDING ──(ArcFace match > 0.65)──→ VERIFYING
    PENDING ──(5 consecutive < 0.65)──→ UNKNOWN
    VERIFYING ──(5/5 same identity)───→ LOCKED ──→ attendance logged
    VERIFYING ──(mismatch)────────────→ PENDING (reset)
    LOCKED ──(track lost > 2s)────────→ (deleted)
    UNKNOWN ──(every 30 frames)───────→ PENDING (re-check)
"""

import csv
import logging
import os
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

from core.gallery import EmbeddingGallery, SearchResult
from core.recognizer import ArcFaceRecognizer
from core.tracker import Track

logger = logging.getLogger("sentryid.state_machine")


# ── Constants ────────────────────────────────────────────────────────────────
CONSECUTIVE_MATCHES_TO_LOCK = 5     # Frames of same identity to confirm
CONSECUTIVE_UNKNOWNS_TO_LABEL = 5   # Frames of no-match to label Unknown
RECHECK_INTERVAL_FRAMES = 30        # Re-check Unknown every N frames
LOST_TIMEOUT_SECONDS = 2.0          # Delete state after track lost this long
ATTENDANCE_COOLDOWN_SECONDS = 3600   # 1-hour per-person cooldown
ATTENDANCE_DIR = "data/attendance"


# ── Enums & Data Classes ────────────────────────────────────────────────────
class IdentityStatus(Enum):
    """States in the identity lifecycle."""
    PENDING = "PENDING"
    VERIFYING = "VERIFYING"
    LOCKED = "LOCKED"
    UNKNOWN = "UNKNOWN"


@dataclass
class IdentityState:
    """
    Full state for a single tracked individual.

    This is the core data structure managed by the state machine.
    """
    track_id: int
    state: IdentityStatus = IdentityStatus.PENDING
    identity: Optional[str] = None
    person_id: str = ""
    confidence: float = 0.0
    consecutive_matches: int = 0
    consecutive_unknowns: int = 0
    frames_seen: int = 0
    frames_since_recheck: int = 0
    last_seen_time: float = 0.0
    first_seen_time: float = 0.0
    attendance_marked: bool = False
    cooldown_until: Optional[float] = None
    last_match_name: Optional[str] = None   # Identity during VERIFYING
    last_similarity: float = 0.0

    @property
    def is_identified(self) -> bool:
        return self.state in (IdentityStatus.VERIFYING, IdentityStatus.LOCKED)

    @property
    def display_name(self) -> str:
        if self.state == IdentityStatus.LOCKED:
            return self.identity or "Unknown"
        elif self.state == IdentityStatus.VERIFYING:
            return f"{self.last_match_name or '?'}..."
        elif self.state == IdentityStatus.UNKNOWN:
            return "Unknown"
        else:
            return "Scanning..."

    @property
    def display_color(self) -> str:
        """Color hint for UI rendering."""
        return {
            IdentityStatus.PENDING: "#FFD700",     # Gold
            IdentityStatus.VERIFYING: "#00BFFF",   # Deep sky blue
            IdentityStatus.LOCKED: "#00FF7F",      # Spring green
            IdentityStatus.UNKNOWN: "#FF4444",      # Red
        }.get(self.state, "#FFFFFF")

    @property
    def needs_recognition(self) -> bool:
        """Whether ArcFace should run for this track."""
        if self.state == IdentityStatus.LOCKED:
            return False
        if self.state == IdentityStatus.UNKNOWN:
            return self.frames_since_recheck >= RECHECK_INTERVAL_FRAMES
        return True  # PENDING and VERIFYING always need recognition


# ── Attendance Logger ────────────────────────────────────────────────────────
class AttendanceLogger:
    """
    Writes attendance records to daily CSV files.

    Format: Name, Person_ID, Track_ID, Timestamp, Camera_ID, Confidence
    Files are stored in data/attendance/attendance_YYYY-MM-DD.csv
    """

    def __init__(self, output_dir: str = ATTENDANCE_DIR) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._daily_records: Dict[str, Set[str]] = {}  # date → set of names logged

    def _get_daily_path(self, date_str: Optional[str] = None) -> Path:
        if date_str is None:
            date_str = time.strftime("%Y-%m-%d")
        return self._output_dir / f"attendance_{date_str}.csv"

    def _ensure_header(self, filepath: Path) -> None:
        """Create CSV with header if it doesn't exist."""
        if not filepath.exists():
            with open(filepath, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Name", "Person_ID", "Track_ID",
                    "Timestamp", "Camera_ID", "Confidence",
                ])

    def log_attendance(
        self,
        name: str,
        person_id: str,
        track_id: int,
        camera_id: str,
        confidence: float,
    ) -> bool:
        """
        Write an attendance record to today's CSV.

        Returns True if the record was written (not a duplicate for today).
        """
        date_str = time.strftime("%Y-%m-%d")
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        filepath = self._get_daily_path(date_str)
        self._ensure_header(filepath)

        with open(filepath, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                name,
                person_id,
                track_id,
                timestamp,
                camera_id,
                f"{confidence:.4f}",
            ])

        logger.info(
            "📋 Attendance logged: %s (ID=%s) Track=%d Camera=%s Conf=%.3f",
            name, person_id, track_id, camera_id, confidence,
        )
        return True

    def get_daily_records(
        self, date_str: Optional[str] = None
    ) -> List[dict]:
        """Read all attendance records for a given date."""
        filepath = self._get_daily_path(date_str)
        if not filepath.exists():
            return []

        records = []
        with open(filepath, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                records.append(dict(row))

        return records


# ── Identity State Machine ───────────────────────────────────────────────────
class IdentityStateMachine:
    """
    Manages identity lifecycle for all tracked individuals.

    Coordinates ArcFace recognition, FAISS gallery search, state
    transitions, and attendance logging.

    Parameters
    ----------
    recognizer : ArcFaceRecognizer
        ArcFace model for generating embeddings.
    gallery : EmbeddingGallery
        FAISS-backed identity gallery.
    camera_id : str
        Camera identifier for attendance records.
    attendance_dir : str
        Directory for attendance CSV files.
    cooldown_seconds : int
        Per-person attendance cooldown in seconds.
    """

    def __init__(
        self,
        recognizer: ArcFaceRecognizer,
        gallery: EmbeddingGallery,
        camera_id: str = "cam_0",
        attendance_dir: str = ATTENDANCE_DIR,
        cooldown_seconds: int = ATTENDANCE_COOLDOWN_SECONDS,
    ) -> None:
        self._recognizer = recognizer
        self._gallery = gallery
        self._camera_id = camera_id
        self._cooldown_seconds = cooldown_seconds

        # Track state registry: track_id → IdentityState
        self._states: Dict[int, IdentityState] = {}

        # Per-person cooldown tracking (name → cooldown_until timestamp)
        self._person_cooldowns: Dict[str, float] = {}

        # Attendance logger
        self._attendance = AttendanceLogger(attendance_dir)

        # Stats
        self._total_identifications = 0
        self._total_attendance_marks = 0

        logger.info(
            "IdentityStateMachine initialised: camera=%s, "
            "gallery=%d persons, cooldown=%ds",
            camera_id, gallery.num_persons, cooldown_seconds,
        )

    # ── Core Update ──────────────────────────────────────────────────────
    def update(
        self,
        track: Track,
        aligned_face: Optional[np.ndarray] = None,
    ) -> IdentityState:
        """
        Update the identity state for a given track.

        If the track needs recognition and an aligned face crop is
        provided, runs ArcFace → FAISS search and transitions state.

        Parameters
        ----------
        track : Track
            Current track from ByteTracker.
        aligned_face : np.ndarray or None
            112×112 aligned face crop (None = skip recognition).

        Returns
        -------
        IdentityState
            Updated identity state for this track.
        """
        track_id = track.track_id
        now = time.time()

        # ── Get or create state ──────────────────────────────────────
        if track_id not in self._states:
            state = IdentityState(
                track_id=track_id,
                first_seen_time=now,
                last_seen_time=now,
            )
            self._states[track_id] = state
            logger.debug("New track state: T%d → PENDING", track_id)
        else:
            state = self._states[track_id]

        state.frames_seen += 1
        state.last_seen_time = now
        state.frames_since_recheck += 1

        # ── Skip recognition if LOCKED ───────────────────────────────
        if state.state == IdentityStatus.LOCKED:
            return state

        # ── Skip if no face crop available ───────────────────────────
        if aligned_face is None:
            return state

        # ── Should we run recognition? ───────────────────────────────
        if not state.needs_recognition:
            return state

        # ── Run ArcFace → FAISS search ───────────────────────────────
        if self._gallery.is_empty():
            state.consecutive_unknowns += 1
            if state.consecutive_unknowns >= CONSECUTIVE_UNKNOWNS_TO_LABEL:
                state.state = IdentityStatus.UNKNOWN
                state.frames_since_recheck = 0
            return state

        result = self._recognizer.get_embedding(aligned_face)
        search_result = self._gallery.search(result.embedding)

        state.last_similarity = search_result.similarity
        state.confidence = search_result.similarity

        # ── State transitions ────────────────────────────────────────
        if state.state == IdentityStatus.PENDING:
            self._handle_pending(state, search_result)

        elif state.state == IdentityStatus.VERIFYING:
            self._handle_verifying(state, search_result)

        elif state.state == IdentityStatus.UNKNOWN:
            self._handle_unknown(state, search_result)

        return state

    # ── State Handlers ───────────────────────────────────────────────────
    def _handle_pending(
        self, state: IdentityState, result: SearchResult
    ) -> None:
        """Handle a track in PENDING state."""
        if result.is_match:
            # Transition to VERIFYING
            state.state = IdentityStatus.VERIFYING
            state.last_match_name = result.identity
            state.person_id = result.person_id
            state.consecutive_matches = 1
            state.consecutive_unknowns = 0
            logger.debug(
                "T%d: PENDING → VERIFYING (%s, sim=%.3f)",
                state.track_id, result.identity, result.similarity,
            )
        else:
            state.consecutive_unknowns += 1
            if state.consecutive_unknowns >= CONSECUTIVE_UNKNOWNS_TO_LABEL:
                state.state = IdentityStatus.UNKNOWN
                state.frames_since_recheck = 0
                logger.debug(
                    "T%d: PENDING → UNKNOWN (no match for %d frames)",
                    state.track_id, state.consecutive_unknowns,
                )

    def _handle_verifying(
        self, state: IdentityState, result: SearchResult
    ) -> None:
        """Handle a track in VERIFYING state."""
        if result.is_match and result.identity == state.last_match_name:
            # Same person — increment counter
            state.consecutive_matches += 1
            state.confidence = result.similarity

            if state.consecutive_matches >= CONSECUTIVE_MATCHES_TO_LOCK:
                # ── LOCK the identity ────────────────────────────────
                state.state = IdentityStatus.LOCKED
                state.identity = state.last_match_name
                self._total_identifications += 1

                logger.info(
                    "🔒 T%d: VERIFYING → LOCKED as '%s' (conf=%.3f, %d matches)",
                    state.track_id, state.identity,
                    state.confidence, state.consecutive_matches,
                )

                # ── Check attendance ─────────────────────────────────
                self._try_mark_attendance(state)
            else:
                logger.debug(
                    "T%d: VERIFYING %s (%d/%d matches)",
                    state.track_id, state.last_match_name,
                    state.consecutive_matches, CONSECUTIVE_MATCHES_TO_LOCK,
                )
        else:
            # Mismatch — reset to PENDING
            logger.debug(
                "T%d: VERIFYING → PENDING (mismatch: was '%s', got '%s')",
                state.track_id, state.last_match_name,
                result.identity if result.is_match else "Unknown",
            )
            state.state = IdentityStatus.PENDING
            state.consecutive_matches = 0
            state.consecutive_unknowns = 0
            state.last_match_name = None

    def _handle_unknown(
        self, state: IdentityState, result: SearchResult
    ) -> None:
        """Handle a track in UNKNOWN state (periodic re-check)."""
        state.frames_since_recheck = 0  # Reset recheck counter

        if result.is_match:
            # Someone was enrolled since last check
            state.state = IdentityStatus.VERIFYING
            state.last_match_name = result.identity
            state.person_id = result.person_id
            state.consecutive_matches = 1
            state.consecutive_unknowns = 0
            logger.debug(
                "T%d: UNKNOWN → VERIFYING (%s, sim=%.3f)",
                state.track_id, result.identity, result.similarity,
            )
        else:
            logger.debug(
                "T%d: UNKNOWN re-check — still no match (sim=%.3f)",
                state.track_id, result.similarity,
            )

    # ── Attendance ───────────────────────────────────────────────────────
    def _try_mark_attendance(self, state: IdentityState) -> None:
        """Mark attendance if eligible (not already marked, no cooldown)."""
        name = state.identity
        if name is None:
            return

        # Check if already marked
        if state.attendance_marked:
            return

        # Check per-person cooldown
        now = time.time()
        cooldown = self._person_cooldowns.get(name)
        if cooldown is not None and now < cooldown:
            remaining = cooldown - now
            logger.debug(
                "T%d: Attendance cooldown for '%s' — %ds remaining",
                state.track_id, name, int(remaining),
            )
            state.cooldown_until = cooldown
            return

        # ── Log attendance ───────────────────────────────────────────
        self._attendance.log_attendance(
            name=name,
            person_id=state.person_id,
            track_id=state.track_id,
            camera_id=self._camera_id,
            confidence=state.confidence,
        )

        state.attendance_marked = True
        state.cooldown_until = now + self._cooldown_seconds
        self._person_cooldowns[name] = state.cooldown_until
        self._total_attendance_marks += 1

    # ── Track Cleanup ────────────────────────────────────────────────────
    def cleanup_lost_tracks(self, active_track_ids: List[int]) -> int:
        """
        Remove states for tracks that are no longer active.

        A track is removed if:
            - Its track_id is not in active_track_ids
            - It was last seen more than LOST_TIMEOUT_SECONDS ago

        Parameters
        ----------
        active_track_ids : list of int
            Currently active track IDs from ByteTracker.

        Returns
        -------
        int
            Number of states removed.
        """
        now = time.time()
        active_set = set(active_track_ids)
        to_remove = []

        for track_id, state in self._states.items():
            if track_id not in active_set:
                elapsed = now - state.last_seen_time
                if elapsed > LOST_TIMEOUT_SECONDS:
                    to_remove.append(track_id)

        for track_id in to_remove:
            state = self._states[track_id]
            logger.debug(
                "Cleaning up T%d (state=%s, identity=%s, last_seen=%.1fs ago)",
                track_id, state.state.value, state.identity,
                now - state.last_seen_time,
            )
            del self._states[track_id]

        if to_remove:
            logger.debug("Cleaned up %d lost track states", len(to_remove))

        return len(to_remove)

    # ── Query Methods ────────────────────────────────────────────────────
    def get_state(self, track_id: int) -> Optional[IdentityState]:
        """Get the identity state for a specific track."""
        return self._states.get(track_id)

    def get_all_states(self) -> Dict[int, IdentityState]:
        """Get all current identity states."""
        return dict(self._states)

    def get_display_info(self, track_id: int) -> dict:
        """
        Get UI-ready display information for a track.

        Returns
        -------
        dict with keys:
            track_id, name, state, confidence, color,
            attendance_marked, frames_seen
        """
        state = self._states.get(track_id)
        if state is None:
            return {
                "track_id": track_id,
                "name": "Scanning...",
                "state": "PENDING",
                "confidence": 0.0,
                "color": "#FFD700",
                "attendance_marked": False,
                "frames_seen": 0,
            }

        return {
            "track_id": track_id,
            "name": state.display_name,
            "state": state.state.value,
            "confidence": round(state.confidence, 3),
            "color": state.display_color,
            "attendance_marked": state.attendance_marked,
            "frames_seen": state.frames_seen,
            "person_id": state.person_id,
        }

    def get_daily_attendance(
        self, date_str: Optional[str] = None
    ) -> List[dict]:
        """Get all attendance records for a given date."""
        return self._attendance.get_daily_records(date_str)

    # ── Properties ───────────────────────────────────────────────────────
    @property
    def active_states_count(self) -> int:
        return len(self._states)

    @property
    def locked_count(self) -> int:
        return sum(
            1 for s in self._states.values()
            if s.state == IdentityStatus.LOCKED
        )

    @property
    def total_identifications(self) -> int:
        return self._total_identifications

    @property
    def total_attendance_marks(self) -> int:
        return self._total_attendance_marks

    def summary(self) -> dict:
        """Serialisable summary for logging / API."""
        states_by_status = {}
        for s in self._states.values():
            key = s.state.value
            states_by_status[key] = states_by_status.get(key, 0) + 1

        return {
            "active_states": len(self._states),
            "states_by_status": states_by_status,
            "total_identifications": self._total_identifications,
            "total_attendance_marks": self._total_attendance_marks,
            "gallery_persons": self._gallery.num_persons,
            "camera_id": self._camera_id,
        }

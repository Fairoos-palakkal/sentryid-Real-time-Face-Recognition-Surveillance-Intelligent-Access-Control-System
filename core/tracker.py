"""
SentryID ByteTrack Integration
================================
Wraps the BYTETracker algorithm for multi-object tracking with
identity persistence. Implements two-stage association — high-confidence
matches first, then "rescue" of low-confidence detections to maintain
track continuity through occlusion and blur.

Pipeline Position:
    FrameProducer → FaceDetector → [ByteTracker] → Recognizer

Features:
    - Assigns stable Track_IDs across frames
    - Two-stage association (high-conf + rescue low-conf detections)
    - Lost buffer keeps tracks alive for N frames after disappearance
    - is_new flag triggers ArcFace recognition only for new tracks
"""

import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger("sentryid.tracker")


# ── Data Classes ─────────────────────────────────────────────────────────────
@dataclass
class Track:
    """Single tracked individual."""
    track_id: int
    bbox: np.ndarray                     # [x1, y1, x2, y2]
    confidence: float = 0.0
    is_new: bool = False                 # True on first appearance in session
    frames_tracked: int = 0              # Total frames this track has been active
    frames_since_update: int = 0         # Frames since last detection match
    state: str = "tracked"               # "tracked", "lost", "removed"

    @property
    def center(self) -> Tuple[float, float]:
        return (
            float(self.bbox[0] + self.bbox[2]) / 2,
            float(self.bbox[1] + self.bbox[3]) / 2,
        )

    @property
    def area(self) -> float:
        return float(
            (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])
        )

    @property
    def tlwh(self) -> np.ndarray:
        """Convert to [top, left, width, height] format."""
        return np.array([
            self.bbox[0],
            self.bbox[1],
            self.bbox[2] - self.bbox[0],
            self.bbox[3] - self.bbox[1],
        ], dtype=np.float32)


@dataclass
class TrackerStats:
    """Runtime statistics for the tracker."""
    total_frames: int = 0
    active_tracks: int = 0
    lost_tracks: int = 0
    total_tracks_created: int = 0
    total_tracks_removed: int = 0
    last_update_ms: float = 0.0
    avg_update_ms: float = 0.0
    _update_times: list = field(default_factory=list, repr=False)

    def record(self, update_ms: float) -> None:
        self._update_times.append(update_ms)
        if len(self._update_times) > 60:
            self._update_times = self._update_times[-60:]
        self.avg_update_ms = sum(self._update_times) / len(self._update_times)
        self.last_update_ms = update_ms
        self.total_frames += 1


# ── IoU Utility ──────────────────────────────────────────────────────────────
def _iou_batch(
    bboxes_a: np.ndarray,
    bboxes_b: np.ndarray,
) -> np.ndarray:
    """
    Compute IoU matrix between two sets of bounding boxes.

    Parameters
    ----------
    bboxes_a : np.ndarray, shape (N, 4) — [x1, y1, x2, y2]
    bboxes_b : np.ndarray, shape (M, 4) — [x1, y1, x2, y2]

    Returns
    -------
    np.ndarray, shape (N, M) — IoU matrix
    """
    n = len(bboxes_a)
    m = len(bboxes_b)
    if n == 0 or m == 0:
        return np.empty((n, m), dtype=np.float32)

    a = bboxes_a[:, np.newaxis, :]  # (N, 1, 4)
    b = bboxes_b[np.newaxis, :, :]  # (1, M, 4)

    xx1 = np.maximum(a[..., 0], b[..., 0])
    yy1 = np.maximum(a[..., 1], b[..., 1])
    xx2 = np.minimum(a[..., 2], b[..., 2])
    yy2 = np.minimum(a[..., 3], b[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h

    area_a = (a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1])
    area_b = (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])

    iou = inter / (area_a + area_b - inter + 1e-6)
    return iou.astype(np.float32)


def _linear_assignment(
    cost_matrix: np.ndarray,
    threshold: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Solve the linear assignment problem using scipy.

    Parameters
    ----------
    cost_matrix : np.ndarray, shape (N, M)
        Cost matrix (lower = better match; we use 1 - IoU).
    threshold : float
        Maximum cost for a valid assignment.

    Returns
    -------
    matches : list of (row, col)
    unmatched_rows : list of int
    unmatched_cols : list of int
    """
    from scipy.optimize import linear_sum_assignment

    if cost_matrix.size == 0:
        return (
            [],
            list(range(cost_matrix.shape[0])),
            list(range(cost_matrix.shape[1])),
        )

    # Scipy minimises — our cost is 1 - IoU (lower = better)
    row_ids, col_ids = linear_sum_assignment(cost_matrix)

    matches = []
    unmatched_rows = list(range(cost_matrix.shape[0]))
    unmatched_cols = list(range(cost_matrix.shape[1]))

    for r, c in zip(row_ids, col_ids):
        if cost_matrix[r, c] > threshold:
            continue
        matches.append((r, c))
        if r in unmatched_rows:
            unmatched_rows.remove(r)
        if c in unmatched_cols:
            unmatched_cols.remove(c)

    return matches, unmatched_rows, unmatched_cols


# ── Internal Track State ─────────────────────────────────────────────────────
class _STrack:
    """Internal mutable track representation for the tracker."""

    _next_id: int = 0

    def __init__(self, bbox: np.ndarray, score: float) -> None:
        self.bbox = bbox.astype(np.float32)
        self.score = score
        self.track_id = 0
        self.frames_tracked = 0
        self.frames_since_update = 0
        self.state = "new"  # "new", "tracked", "lost", "removed"
        self.is_activated = False

    def activate(self, frame_id: int) -> None:
        """Activate a new track and assign an ID."""
        _STrack._next_id += 1
        self.track_id = _STrack._next_id
        self.state = "tracked"
        self.is_activated = True
        self.frames_tracked = 1
        self.frames_since_update = 0

    def reactivate(self, new_bbox: np.ndarray, new_score: float) -> None:
        """Reactivate a lost track with new detection."""
        self.bbox = new_bbox.astype(np.float32)
        self.score = new_score
        self.state = "tracked"
        self.is_activated = True
        self.frames_tracked += 1
        self.frames_since_update = 0

    def update(self, new_bbox: np.ndarray, new_score: float) -> None:
        """Update a tracked target with new detection."""
        self.bbox = new_bbox.astype(np.float32)
        self.score = new_score
        self.frames_tracked += 1
        self.frames_since_update = 0

    def mark_lost(self) -> None:
        """Mark track as lost."""
        self.state = "lost"
        self.frames_since_update += 1

    def mark_removed(self) -> None:
        """Mark track as removed."""
        self.state = "removed"

    @staticmethod
    def reset_id_counter() -> None:
        """Reset the ID counter (for testing)."""
        _STrack._next_id = 0


# ── ByteTracker ──────────────────────────────────────────────────────────────
class ByteTracker:
    """
    ByteTrack-style multi-object tracker with two-stage association.

    Stage 1: Match high-confidence detections to active tracks using IoU.
    Stage 2: "Rescue" low-confidence detections (0.1–track_thresh) by
             matching them to unmatched tracks from Stage 1.

    Parameters
    ----------
    track_thresh : float
        Confidence threshold separating high/low detections (default: 0.5).
    match_thresh : float
        IoU threshold for matching (cost = 1 - IoU; match if cost < thresh).
        Default: 0.8 means IoU > 0.2 is a valid match.
    track_buffer : int
        Number of frames to keep a lost track alive before removing.
    frame_rate : int
        Expected frame rate (used for track buffer time calculation).
    low_thresh : float
        Minimum confidence for "rescue" low-confidence detections.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.8,
        track_buffer: int = 30,
        frame_rate: int = 30,
        low_thresh: float = 0.1,
    ) -> None:
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.frame_rate = frame_rate
        self.low_thresh = low_thresh

        # Track pools
        self._tracked_stracks: List[_STrack] = []
        self._lost_stracks: List[_STrack] = []
        self._removed_stracks: List[_STrack] = []

        # Session state
        self._frame_id: int = 0
        self._seen_track_ids: Set[int] = set()

        # Stats
        self.stats = TrackerStats()

        # Reset ID counter for fresh session
        _STrack.reset_id_counter()

        logger.info(
            "ByteTracker initialised: track_thresh=%.2f, match_thresh=%.2f, "
            "buffer=%d, frame_rate=%d",
            track_thresh, match_thresh, track_buffer, frame_rate,
        )

    def update(
        self,
        bboxes: np.ndarray,
        scores: np.ndarray,
    ) -> List[Track]:
        """
        Update tracker with new detections.

        Parameters
        ----------
        bboxes : np.ndarray, shape (N, 4)
            Detection bounding boxes [x1, y1, x2, y2].
        scores : np.ndarray, shape (N,)
            Detection confidence scores.

        Returns
        -------
        List[Track]
            Currently active tracks with updated positions.
        """
        t0 = time.perf_counter()
        self._frame_id += 1

        # ── Split detections into high/low confidence ────────────────
        if len(bboxes) == 0:
            high_dets = []
            low_dets = []
        else:
            high_mask = scores >= self.track_thresh
            low_mask = (scores >= self.low_thresh) & (scores < self.track_thresh)

            high_dets = [
                _STrack(bboxes[i], scores[i])
                for i in range(len(bboxes))
                if high_mask[i]
            ]
            low_dets = [
                _STrack(bboxes[i], scores[i])
                for i in range(len(bboxes))
                if low_mask[i]
            ]

        # ── Combine tracked and recently-lost tracks ─────────────────
        active_stracks = [
            t for t in self._tracked_stracks if t.is_activated
        ]

        # ── Stage 1: Match high-conf detections to active tracks ─────
        if active_stracks and high_dets:
            track_bboxes = np.array([t.bbox for t in active_stracks])
            det_bboxes = np.array([d.bbox for d in high_dets])
            iou_matrix = _iou_batch(track_bboxes, det_bboxes)
            cost_matrix = 1.0 - iou_matrix

            matches_s1, unmatched_tracks_s1, unmatched_dets_s1 = (
                _linear_assignment(cost_matrix, self.match_thresh)
            )
        else:
            matches_s1 = []
            unmatched_tracks_s1 = list(range(len(active_stracks)))
            unmatched_dets_s1 = list(range(len(high_dets)))

        # Apply Stage 1 matches
        for t_idx, d_idx in matches_s1:
            track = active_stracks[t_idx]
            det = high_dets[d_idx]
            track.update(det.bbox, det.score)

        # ── Stage 2: "Rescue" — match low-conf dets to unmatched tracks
        remaining_tracks = [active_stracks[i] for i in unmatched_tracks_s1]

        if remaining_tracks and low_dets:
            track_bboxes = np.array([t.bbox for t in remaining_tracks])
            det_bboxes = np.array([d.bbox for d in low_dets])
            iou_matrix = _iou_batch(track_bboxes, det_bboxes)
            cost_matrix = 1.0 - iou_matrix

            matches_s2, unmatched_tracks_s2, _ = (
                _linear_assignment(cost_matrix, self.match_thresh)
            )
        else:
            matches_s2 = []
            unmatched_tracks_s2 = list(range(len(remaining_tracks)))

        # Apply Stage 2 matches
        for t_idx, d_idx in matches_s2:
            track = remaining_tracks[t_idx]
            det = low_dets[d_idx]
            track.update(det.bbox, det.score)

        # ── Mark unmatched tracks as lost ────────────────────────────
        final_unmatched = [remaining_tracks[i] for i in unmatched_tracks_s2]
        for track in final_unmatched:
            track.mark_lost()
            if track not in self._lost_stracks:
                self._lost_stracks.append(track)

        # ── Try to reactivate lost tracks with unmatched high-conf dets
        unmatched_high_dets = [high_dets[i] for i in unmatched_dets_s1]

        if self._lost_stracks and unmatched_high_dets:
            lost_bboxes = np.array([t.bbox for t in self._lost_stracks])
            det_bboxes = np.array([d.bbox for d in unmatched_high_dets])
            iou_matrix = _iou_batch(lost_bboxes, det_bboxes)
            cost_matrix = 1.0 - iou_matrix

            matches_lost, _, remaining_new_dets = (
                _linear_assignment(cost_matrix, self.match_thresh)
            )

            for t_idx, d_idx in matches_lost:
                lost_track = self._lost_stracks[t_idx]
                det = unmatched_high_dets[d_idx]
                lost_track.reactivate(det.bbox, det.score)

            # Remove reactivated from lost pool
            reactivated_ids = {self._lost_stracks[t].track_id for t, _ in matches_lost}
            self._lost_stracks = [
                t for t in self._lost_stracks if t.track_id not in reactivated_ids
            ]

            # Remaining detections become new tracks
            final_new_dets = [unmatched_high_dets[i] for i in remaining_new_dets]
        else:
            final_new_dets = unmatched_high_dets

        # ── Create new tracks for unmatched high-conf detections ─────
        for det in final_new_dets:
            det.activate(self._frame_id)
            self.stats.total_tracks_created += 1

        # ── Build current tracked list ───────────────────────────────
        self._tracked_stracks = [
            t for t in active_stracks if t.state == "tracked"
        ]

        # Add reactivated lost tracks
        for t in list(self._lost_stracks):
            if t.state == "tracked":
                self._tracked_stracks.append(t)
        self._lost_stracks = [t for t in self._lost_stracks if t.state == "lost"]

        # Add newly created tracks
        self._tracked_stracks.extend(final_new_dets)

        # ── Prune expired lost tracks ────────────────────────────────
        pruned_lost = []
        for t in self._lost_stracks:
            t.frames_since_update += 1
            if t.frames_since_update <= self.track_buffer:
                pruned_lost.append(t)
            else:
                t.mark_removed()
                self._removed_stracks.append(t)
                self.stats.total_tracks_removed += 1

        self._lost_stracks = pruned_lost

        # Cap removed list to prevent memory leak
        if len(self._removed_stracks) > 1000:
            self._removed_stracks = self._removed_stracks[-500:]

        # ── Build output ─────────────────────────────────────────────
        output_tracks = []
        for strack in self._tracked_stracks:
            is_new = strack.track_id not in self._seen_track_ids
            if is_new:
                self._seen_track_ids.add(strack.track_id)

            output_tracks.append(Track(
                track_id=strack.track_id,
                bbox=strack.bbox.copy(),
                confidence=strack.score,
                is_new=is_new,
                frames_tracked=strack.frames_tracked,
                frames_since_update=strack.frames_since_update,
                state=strack.state,
            ))

        # Update stats
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.stats.record(elapsed_ms)
        self.stats.active_tracks = len(self._tracked_stracks)
        self.stats.lost_tracks = len(self._lost_stracks)

        return output_tracks

    def reset(self) -> None:
        """Reset all tracker state for a new session."""
        self._tracked_stracks.clear()
        self._lost_stracks.clear()
        self._removed_stracks.clear()
        self._frame_id = 0
        self._seen_track_ids.clear()
        _STrack.reset_id_counter()
        self.stats = TrackerStats()
        logger.info("ByteTracker reset")

    @property
    def frame_count(self) -> int:
        return self._frame_id

    @property
    def active_track_count(self) -> int:
        return len(self._tracked_stracks)

    @property
    def lost_track_count(self) -> int:
        return len(self._lost_stracks)

"""
SentryID Pipeline Orchestrator
================================
Ties together FrameProducer, FaceDetector, ByteTracker, ArcFaceRecognizer,
EmbeddingGallery, and IdentityStateMachine into a unified real-time
processing loop.

Architecture:
    FrameProducer (Thread) → Queue(1) → PipelineOrchestrator → output_queue(2)
      ↳ FaceDetector (RetinaFace)
      ↳ ByteTracker  (ByteTrack)
      ↳ ArcFaceRecognizer (triggered by state machine)
      ↳ EmbeddingGallery (FAISS search)
      ↳ IdentityStateMachine (PENDING → VERIFYING → LOCKED)

Features:
    - Rolling FPS calculation via deque(maxlen=30) of timestamps
    - Per-frame latency tracking (end-to-end from capture to result)
    - Identity resolution only for non-LOCKED tracks (CPU-efficient)
    - Thread-safe output queue for downstream consumers (API/UI)
    - Graceful shutdown on KeyboardInterrupt / SIGINT
"""

import logging
import queue
import signal
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from core.detector import Detection, FaceDetector
from core.gallery import EmbeddingGallery
from core.producer import FramePacket, FrameProducer
from core.recognizer import ArcFaceRecognizer
from core.state_machine import IdentityState, IdentityStateMachine, IdentityStatus
from core.tracker import ByteTracker, Track

logger = logging.getLogger("sentryid.pipeline")


# ── Data Classes ─────────────────────────────────────────────────────────────
@dataclass
class PipelineResult:
    """Output of a single pipeline processing cycle."""
    frame: np.ndarray                     # Original BGR frame
    frame_id: int                         # Monotonic frame counter
    timestamp: float                      # Capture timestamp
    tracks: List[Track]                   # Active tracked individuals
    detections: List[Detection]           # Raw face detections (pre-tracking)
    new_track_ids: List[int]              # Track IDs needing identity resolution
    identity_states: List[IdentityState] = field(default_factory=list)
    inference_ms: float = 0.0            # Detection inference time
    tracking_ms: float = 0.0             # Tracker update time
    recognition_ms: float = 0.0          # ArcFace + FAISS time (total for all faces)
    frame_ms: float = 0.0               # Total end-to-end processing time
    fps: float = 0.0                     # Rolling FPS
    source_id: str = ""                  # Camera identifier
    identities_locked: int = 0           # Count of LOCKED identities this frame
    identities_pending: int = 0          # Count of PENDING identities this frame

    @property
    def display_tracks(self) -> List[dict]:
        """Get display-ready track info for UI rendering."""
        info = []
        state_map = {s.track_id: s for s in self.identity_states}
        for track in self.tracks:
            state = state_map.get(track.track_id)
            info.append({
                "track_id": track.track_id,
                "bbox": track.bbox.tolist(),
                "name": state.display_name if state else "Scanning...",
                "state": state.state.value if state else "PENDING",
                "confidence": round(state.confidence, 3) if state else 0.0,
                "color": state.display_color if state else "#FFD700",
                "attendance_marked": state.attendance_marked if state else False,
            })
        return info


@dataclass
class PipelineConfig:
    """Configuration for the pipeline orchestrator."""
    # Camera
    source: Union[int, str] = 0
    camera_id: str = "cam_0"
    capture_width: int = 1280
    capture_height: int = 720
    capture_fps: int = 30

    # Detection
    detection_model: Optional[str] = None
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.4
    input_size: Tuple[int, int] = (640, 640)
    align_faces: bool = True

    # Recognition
    recognition_model: Optional[str] = None
    gallery_dir: str = "data/gallery"
    similarity_threshold: float = 0.65
    enable_recognition: bool = True

    # Tracking
    track_thresh: float = 0.5
    match_thresh: float = 0.8
    track_buffer: int = 30
    frame_rate: int = 30
    low_thresh: float = 0.1

    # Attendance
    attendance_dir: str = "data/attendance"
    attendance_cooldown: int = 3600

    # Pipeline
    output_queue_size: int = 2
    max_reconnect_attempts: int = 10
    reconnect_delay: float = 2.0


@dataclass
class PipelineStats:
    """Aggregate performance statistics."""
    frames_processed: int = 0
    total_detections: int = 0
    total_new_tracks: int = 0
    total_recognitions: int = 0
    total_identifications: int = 0
    total_attendance_marks: int = 0
    avg_fps: float = 0.0
    avg_inference_ms: float = 0.0
    avg_tracking_ms: float = 0.0
    avg_recognition_ms: float = 0.0
    avg_frame_ms: float = 0.0
    uptime_seconds: float = 0.0
    producer_drops: int = 0


# ── Pipeline Orchestrator ────────────────────────────────────────────────────
class PipelineOrchestrator:
    """
    Main vision pipeline orchestrating frame capture, detection, tracking,
    recognition, and identity management.

    Pulls frames from a threaded FrameProducer, runs RetinaFace detection,
    updates ByteTrack, triggers ArcFace recognition for non-LOCKED tracks,
    manages identity state transitions, and pushes PipelineResult objects
    to an output queue for consumption by the API/UI layer.

    Parameters
    ----------
    config : PipelineConfig
        Pipeline configuration parameters.
    on_result : callable, optional
        Callback invoked with each PipelineResult (for synchronous consumers).
    """

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        on_result: Optional[Callable[[PipelineResult], None]] = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self._on_result = on_result

        # Output queue for async consumers
        self._output_queue: queue.Queue = queue.Queue(
            maxsize=self.config.output_queue_size
        )

        # Rolling FPS tracker
        self._frame_times: deque = deque(maxlen=30)
        self._start_time: float = 0.0

        # Rolling recognition time tracker
        self._recognition_times: deque = deque(maxlen=30)

        # Control
        self._stop_event = threading.Event()
        self._is_running = False

        # Components (lazy-initialized in start())
        self._producer: Optional[FrameProducer] = None
        self._detector: Optional[FaceDetector] = None
        self._tracker: Optional[ByteTracker] = None
        self._recognizer: Optional[ArcFaceRecognizer] = None
        self._gallery: Optional[EmbeddingGallery] = None
        self._state_machine: Optional[IdentityStateMachine] = None

        # Stats
        self._stats = PipelineStats()

        logger.info("PipelineOrchestrator created with config: %s", self.config)

    # ── Component Initialization ─────────────────────────────────────────
    def _init_producer(self) -> FrameProducer:
        """Create and configure the frame producer."""
        producer = FrameProducer(
            source=self.config.source,
            camera_id=self.config.camera_id,
            target_width=self.config.capture_width,
            target_height=self.config.capture_height,
            target_fps=self.config.capture_fps,
            reconnect_delay=self.config.reconnect_delay,
            max_reconnect_attempts=self.config.max_reconnect_attempts,
        )
        return producer

    def _init_detector(self) -> FaceDetector:
        """Create and configure the face detector."""
        detector = FaceDetector(
            model_path=self.config.detection_model,
            input_size=self.config.input_size,
            confidence_threshold=self.config.confidence_threshold,
            nms_threshold=self.config.nms_threshold,
        )
        return detector

    def _init_tracker(self) -> ByteTracker:
        """Create and configure the ByteTrack tracker."""
        tracker = ByteTracker(
            track_thresh=self.config.track_thresh,
            match_thresh=self.config.match_thresh,
            track_buffer=self.config.track_buffer,
            frame_rate=self.config.frame_rate,
            low_thresh=self.config.low_thresh,
        )
        return tracker

    def _init_recognizer(self) -> ArcFaceRecognizer:
        """Create and configure the ArcFace recognizer."""
        recognizer = ArcFaceRecognizer(
            model_path=self.config.recognition_model,
        )
        return recognizer

    def _init_gallery(self) -> EmbeddingGallery:
        """Create and load the embedding gallery."""
        gallery = EmbeddingGallery(
            gallery_dir=self.config.gallery_dir,
            similarity_threshold=self.config.similarity_threshold,
        )
        return gallery

    def _init_state_machine(self) -> IdentityStateMachine:
        """Create and configure the identity state machine."""
        state_machine = IdentityStateMachine(
            recognizer=self._recognizer,
            gallery=self._gallery,
            camera_id=self.config.camera_id,
            attendance_dir=self.config.attendance_dir,
            cooldown_seconds=self.config.attendance_cooldown,
        )
        return state_machine

    # ── Detection to Track Matching ──────────────────────────────────────
    @staticmethod
    def _match_tracks_to_detections(
        tracks: List[Track],
        detections: List[Detection],
    ) -> Dict[int, Detection]:
        """
        Match each track to its closest detection by IoU for aligned crop access.

        Returns a dict of track_id → Detection (with aligned_face).
        """
        if not tracks or not detections:
            return {}

        track_bboxes = np.array([t.bbox for t in tracks], dtype=np.float32)
        det_bboxes = np.array([d.bbox for d in detections], dtype=np.float32)

        # Compute IoU matrix
        n = len(track_bboxes)
        m = len(det_bboxes)
        a = track_bboxes[:, np.newaxis, :]  # (N, 1, 4)
        b = det_bboxes[np.newaxis, :, :]    # (1, M, 4)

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

        # For each track, find the best matching detection
        mapping = {}
        for i, track in enumerate(tracks):
            best_j = int(np.argmax(iou[i]))
            if iou[i, best_j] > 0.3:  # Minimum IoU for a valid match
                mapping[track.track_id] = detections[best_j]

        return mapping

    # ── Frame Processing ─────────────────────────────────────────────────
    def process_frame(self, frame: np.ndarray) -> PipelineResult:
        """
        Run the full detect → track → recognize pipeline on a single frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image from the camera.

        Returns
        -------
        PipelineResult
            Full pipeline output with identities and timing metrics.
        """
        t_start = time.perf_counter()

        # ── Detection ────────────────────────────────────────────────
        detections = self._detector.detect(frame, align=self.config.align_faces)
        t_detect = time.perf_counter()
        inference_ms = (t_detect - t_start) * 1000

        # ── Tracking ─────────────────────────────────────────────────
        if detections:
            bboxes = np.array([d.bbox for d in detections], dtype=np.float32)
            scores = np.array([d.confidence for d in detections], dtype=np.float32)
        else:
            bboxes = np.empty((0, 4), dtype=np.float32)
            scores = np.empty((0,), dtype=np.float32)

        tracks = self._tracker.update(bboxes, scores)
        t_track = time.perf_counter()
        tracking_ms = (t_track - t_detect) * 1000

        # ── Identity new tracks ──────────────────────────────────────
        new_track_ids = [t.track_id for t in tracks if t.is_new]

        # ── Recognition + Identity State Machine ─────────────────────
        recognition_ms = 0.0
        identity_states = []

        if self.config.enable_recognition and self._state_machine is not None:
            t_recog = time.perf_counter()

            # Match tracks to detections for aligned face crops
            track_det_map = self._match_tracks_to_detections(tracks, detections)

            for track in tracks:
                det = track_det_map.get(track.track_id)
                aligned_face = det.aligned_face if det and det.aligned_face is not None else None

                # State machine decides if recognition runs
                state = self._state_machine.update(track, aligned_face)
                identity_states.append(state)

            # Cleanup states for lost tracks
            active_ids = [t.track_id for t in tracks]
            self._state_machine.cleanup_lost_tracks(active_ids)

            recognition_ms = (time.perf_counter() - t_recog) * 1000
            self._recognition_times.append(recognition_ms)

        # ── FPS calculation ──────────────────────────────────────────
        now = time.perf_counter()
        self._frame_times.append(now)
        fps = self._calculate_fps()
        total_ms = (now - t_start) * 1000

        # ── Count identity states ────────────────────────────────────
        locked_count = sum(
            1 for s in identity_states if s.state == IdentityStatus.LOCKED
        )
        pending_count = sum(
            1 for s in identity_states
            if s.state in (IdentityStatus.PENDING, IdentityStatus.VERIFYING)
        )

        result = PipelineResult(
            frame=frame,
            frame_id=self._stats.frames_processed,
            timestamp=time.time(),
            tracks=tracks,
            detections=detections,
            new_track_ids=new_track_ids,
            identity_states=identity_states,
            inference_ms=inference_ms,
            tracking_ms=tracking_ms,
            recognition_ms=recognition_ms,
            frame_ms=total_ms,
            fps=fps,
            source_id=self.config.camera_id,
            identities_locked=locked_count,
            identities_pending=pending_count,
        )

        # Update stats
        self._stats.frames_processed += 1
        self._stats.total_detections += len(detections)
        self._stats.total_new_tracks += len(new_track_ids)
        self._stats.avg_fps = fps
        self._stats.avg_inference_ms = self._detector.stats.avg_inference_ms
        self._stats.avg_tracking_ms = self._tracker.stats.avg_update_ms
        if self._recognition_times:
            self._stats.avg_recognition_ms = (
                sum(self._recognition_times) / len(self._recognition_times)
            )
        if self._state_machine:
            self._stats.total_identifications = self._state_machine.total_identifications
            self._stats.total_attendance_marks = self._state_machine.total_attendance_marks

        return result

    def _calculate_fps(self) -> float:
        """Calculate rolling FPS from timestamp deque."""
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / elapsed

    # ── Main Run Loop ────────────────────────────────────────────────────
    def start(self) -> None:
        """
        Initialize all components and start the producer thread.
        Call run() after start() to begin the processing loop.
        """
        logger.info("Initializing pipeline components...")

        self._detector = self._init_detector()
        self._tracker = self._init_tracker()

        if self.config.enable_recognition:
            self._recognizer = self._init_recognizer()
            self._gallery = self._init_gallery()
            self._state_machine = self._init_state_machine()

        self._producer = self._init_producer()
        self._producer.start()
        self._start_time = time.time()
        self._is_running = True

        logger.info(
            "Pipeline started | source=%s | camera=%s | "
            "recognition=%s | gallery=%d persons",
            self.config.source, self.config.camera_id,
            "enabled" if self.config.enable_recognition else "disabled",
            self._gallery.num_persons if self._gallery else 0,
        )

    def run(self) -> None:
        """
        Main processing loop. Blocks until stop() is called or
        KeyboardInterrupt is received.
        """
        if not self._is_running:
            self.start()

        # Register signal handler for graceful shutdown
        original_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._signal_handler)

        logger.info("Pipeline run loop started — press Ctrl+C to stop")

        try:
            while not self._stop_event.is_set():
                # ── Pull frame from producer ─────────────────────────
                packet = self._producer.get_frame(timeout=1.0)
                if packet is None:
                    if not self._producer.is_alive() and not self._producer.is_stopped:
                        logger.error("Producer thread died unexpectedly")
                        break
                    continue

                # ── Process frame ────────────────────────────────────
                result = self.process_frame(packet.frame)
                result.frame_id = packet.frame_id
                result.timestamp = packet.timestamp
                result.source_id = str(packet.source_id)

                # ── Push to output queue (drop oldest if full) ───────
                try:
                    self._output_queue.get_nowait()
                except queue.Empty:
                    pass
                self._output_queue.put(result)

                # ── Invoke callback if registered ────────────────────
                if self._on_result is not None:
                    try:
                        self._on_result(result)
                    except Exception as e:
                        logger.error("on_result callback error: %s", e)

                # ── Periodic logging ─────────────────────────────────
                if self._stats.frames_processed % 100 == 0:
                    self._log_periodic_stats()

        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received — shutting down")
        finally:
            signal.signal(signal.SIGINT, original_sigint)
            self.stop()

    def run_threaded(self) -> threading.Thread:
        """Start the pipeline run loop in a background thread."""
        thread = threading.Thread(
            target=self.run,
            daemon=True,
            name="PipelineOrchestrator",
        )
        thread.start()
        return thread

    # ── Output Access ────────────────────────────────────────────────────
    def get_result(self, timeout: float = 1.0) -> Optional[PipelineResult]:
        """Get the latest pipeline result from the output queue."""
        try:
            return self._output_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_result_nowait(self) -> Optional[PipelineResult]:
        """Non-blocking result retrieval."""
        try:
            return self._output_queue.get_nowait()
        except queue.Empty:
            return None

    # ── Shutdown ─────────────────────────────────────────────────────────
    def stop(self) -> None:
        """Gracefully stop all pipeline components."""
        if not self._is_running:
            return

        logger.info("Stopping pipeline...")
        self._stop_event.set()

        # Stop producer
        if self._producer is not None:
            self._producer.stop()
            self._producer.join(timeout=5.0)
            if self._producer.is_alive():
                logger.warning("Producer thread did not stop cleanly")

        self._is_running = False

        # Final stats
        self._stats.uptime_seconds = time.time() - self._start_time
        if self._producer:
            self._stats.producer_drops = self._producer.stats.frames_dropped

        logger.info(
            "Pipeline stopped | frames=%d | uptime=%.1fs | avg_fps=%.1f | "
            "detections=%d | identifications=%d | attendance=%d | drops=%d",
            self._stats.frames_processed,
            self._stats.uptime_seconds,
            self._stats.avg_fps,
            self._stats.total_detections,
            self._stats.total_identifications,
            self._stats.total_attendance_marks,
            self._stats.producer_drops,
        )

    def _signal_handler(self, signum: int, frame) -> None:
        """Handle SIGINT for graceful shutdown."""
        logger.info("Signal %d received — initiating shutdown", signum)
        self._stop_event.set()

    def _log_periodic_stats(self) -> None:
        """Log performance stats every N frames."""
        sm_summary = self._state_machine.summary() if self._state_machine else {}
        logger.info(
            "Pipeline stats [frame %d] | FPS=%.1f | "
            "detect=%.1fms | track=%.1fms | recog=%.1fms | "
            "active_tracks=%d | locked=%d | attendance=%d | drops=%d",
            self._stats.frames_processed,
            self._stats.avg_fps,
            self._stats.avg_inference_ms,
            self._stats.avg_tracking_ms,
            self._stats.avg_recognition_ms,
            self._tracker.active_track_count,
            sm_summary.get("states_by_status", {}).get("LOCKED", 0),
            self._stats.total_attendance_marks,
            self._producer.stats.frames_dropped if self._producer else 0,
        )

    # ── Properties ───────────────────────────────────────────────────────
    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def stats(self) -> PipelineStats:
        return self._stats

    @property
    def detector(self) -> Optional[FaceDetector]:
        return self._detector

    @property
    def tracker(self) -> Optional[ByteTracker]:
        return self._tracker

    @property
    def recognizer(self) -> Optional[ArcFaceRecognizer]:
        return self._recognizer

    @property
    def gallery(self) -> Optional[EmbeddingGallery]:
        return self._gallery

    @property
    def state_machine(self) -> Optional[IdentityStateMachine]:
        return self._state_machine

    @property
    def producer(self) -> Optional[FrameProducer]:
        return self._producer


# ── CLI Entry Point ──────────────────────────────────────────────────────────
def main() -> None:
    """Run the pipeline from the command line."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="SentryID Vision Pipeline")
    parser.add_argument(
        "--source", type=str, default="0",
        help="Camera source (index or RTSP URL)",
    )
    parser.add_argument(
        "--camera-id", type=str, default="cam_0",
        help="Camera identifier",
    )
    parser.add_argument(
        "--width", type=int, default=1280,
        help="Capture width",
    )
    parser.add_argument(
        "--height", type=int, default=720,
        help="Capture height",
    )
    parser.add_argument(
        "--detection-model", type=str, default=None,
        help="Path to RetinaFace ONNX model",
    )
    parser.add_argument(
        "--recognition-model", type=str, default=None,
        help="Path to ArcFace ONNX model",
    )
    parser.add_argument(
        "--gallery-dir", type=str, default="data/gallery",
        help="Gallery directory",
    )
    parser.add_argument(
        "--no-recognition", action="store_true",
        help="Disable face recognition (detection + tracking only)",
    )
    args = parser.parse_args()

    # Resolve source — try int first
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    config = PipelineConfig(
        source=source,
        camera_id=args.camera_id,
        capture_width=args.width,
        capture_height=args.height,
        detection_model=args.detection_model,
        recognition_model=args.recognition_model,
        gallery_dir=args.gallery_dir,
        enable_recognition=not args.no_recognition,
    )

    def on_result(result: PipelineResult) -> None:
        """Print result summary for each frame."""
        id_strs = []
        for state in result.identity_states:
            name = state.display_name
            status = state.state.value[0]  # First letter: P/V/L/U
            id_strs.append(f"T{state.track_id}:{name}({status})")

        track_str = ", ".join(id_strs) if id_strs else "none"

        print(
            f"[{result.frame_id:06d}] "
            f"FPS={result.fps:5.1f} | "
            f"det={len(result.detections)} | "
            f"ids=[{track_str}] | "
            f"detect={result.inference_ms:5.1f}ms | "
            f"recog={result.recognition_ms:5.1f}ms | "
            f"total={result.frame_ms:5.1f}ms"
        )

    pipeline = PipelineOrchestrator(config=config, on_result=on_result)
    pipeline.run()


if __name__ == "__main__":
    main()

"""
SentryID Frame Producer
========================
Threaded frame grabber using a maxsize=1 queue to ensure the pipeline
always processes the most recent frame. Stale frames are silently dropped.

Architecture:
    FrameProducer (Thread) → Queue(maxsize=1) → Pipeline Consumer

Usage:
    producer = FrameProducer(source=0)
    producer.start()
    frame = producer.get_frame(timeout=1.0)
    producer.stop()
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Union

import cv2
import numpy as np

logger = logging.getLogger("sentryid.producer")


# ── Data Classes ─────────────────────────────────────────────────────────────
@dataclass
class FramePacket:
    """Timestamped frame wrapper for pipeline consumption."""
    frame: np.ndarray
    frame_id: int
    timestamp: float
    source_id: Union[int, str]
    width: int = 0
    height: int = 0

    def __post_init__(self) -> None:
        if self.frame is not None:
            self.height, self.width = self.frame.shape[:2]


@dataclass
class ProducerStats:
    """Runtime statistics for the frame producer."""
    frames_captured: int = 0
    frames_dropped: int = 0
    total_drops: int = 0
    avg_capture_ms: float = 0.0
    source_fps: float = 0.0
    is_running: bool = False
    _capture_times: list = field(default_factory=list, repr=False)

    def record_capture(self, elapsed_ms: float) -> None:
        self._capture_times.append(elapsed_ms)
        # Rolling window of 60 samples
        if len(self._capture_times) > 60:
            self._capture_times = self._capture_times[-60:]
        self.avg_capture_ms = sum(self._capture_times) / len(self._capture_times)


# ── Frame Producer Thread ────────────────────────────────────────────────────
class FrameProducer(threading.Thread):
    """
    High-performance frame grabber running in a dedicated thread.

    Uses a maxsize=1 queue to guarantee the consumer always sees the
    latest frame. When the queue is full, the oldest frame is discarded
    before the new frame is enqueued (drop-oldest policy).

    Parameters
    ----------
    source : int or str
        Camera index (0, 1, ...) or RTSP/HTTP stream URL.
    camera_id : str
        Logical camera identifier for multi-camera setups.
    target_width : int
        Desired capture width (CAP_PROP_FRAME_WIDTH).
    target_height : int
        Desired capture height (CAP_PROP_FRAME_HEIGHT).
    target_fps : int
        Desired capture FPS (CAP_PROP_FPS).
    reconnect_delay : float
        Seconds to wait before attempting reconnection on failure.
    max_reconnect_attempts : int
        Maximum consecutive reconnection attempts before giving up.
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        camera_id: str = "cam_0",
        target_width: int = 1280,
        target_height: int = 720,
        target_fps: int = 30,
        reconnect_delay: float = 2.0,
        max_reconnect_attempts: int = 10,
    ) -> None:
        super().__init__(daemon=True, name=f"FrameProducer-{camera_id}")
        self.source = source
        self.camera_id = camera_id
        self.target_width = target_width
        self.target_height = target_height
        self.target_fps = target_fps
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_attempts = max_reconnect_attempts

        # Thread-safe frame queue: maxsize=1 ensures latest-frame-only
        self._frame_queue: queue.Queue = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # Internal state
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_counter: int = 0
        self._drop_counter: int = 0
        self._drop_log_interval: int = 100  # Log every N drops

        # Public stats
        self.stats = ProducerStats()

    # ── Lifecycle ────────────────────────────────────────────────────────
    def _open_capture(self) -> bool:
        """Open the video capture device with configured properties."""
        try:
            if isinstance(self.source, str) and (
                self.source.startswith("rtsp://")
                or self.source.startswith("http://")
                or self.source.startswith("https://")
            ):
                # Network stream — use FFMPEG backend
                self._cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                logger.info("Opening network stream: %s", self.source)
            else:
                # Local camera
                self._cap = cv2.VideoCapture(int(self.source))
                logger.info("Opening local camera: %s", self.source)

            if not self._cap.isOpened():
                logger.error("Failed to open capture source: %s", self.source)
                return False

            # Set capture properties
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)

            # Reduce internal buffer to minimize latency
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            # Read actual properties
            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)

            self.stats.source_fps = actual_fps
            logger.info(
                "Capture opened: %dx%d @ %.1f FPS (requested: %dx%d @ %d FPS)",
                actual_w, actual_h, actual_fps,
                self.target_width, self.target_height, self.target_fps,
            )
            return True

        except Exception as e:
            logger.error("Exception opening capture: %s", e)
            return False

    def _release_capture(self) -> None:
        """Safely release the capture device."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    def run(self) -> None:
        """Main capture loop (runs in thread)."""
        self.stats.is_running = True
        reconnect_attempts = 0

        logger.info(
            "FrameProducer started [%s] source=%s",
            self.camera_id, self.source,
        )

        while not self._stop_event.is_set():
            # ── Open / Reconnect ─────────────────────────────────────
            if self._cap is None or not self._cap.isOpened():
                if reconnect_attempts >= self.max_reconnect_attempts:
                    logger.error(
                        "Max reconnect attempts (%d) reached. Shutting down producer.",
                        self.max_reconnect_attempts,
                    )
                    break

                self._release_capture()
                if not self._open_capture():
                    reconnect_attempts += 1
                    logger.warning(
                        "Reconnect attempt %d/%d in %.1fs...",
                        reconnect_attempts, self.max_reconnect_attempts,
                        self.reconnect_delay,
                    )
                    self._stop_event.wait(self.reconnect_delay)
                    continue

                reconnect_attempts = 0  # Reset on successful open

            # ── Grab Frame ───────────────────────────────────────────
            t0 = time.perf_counter()
            ret, frame = self._cap.read()
            capture_ms = (time.perf_counter() - t0) * 1000

            if not ret or frame is None:
                logger.warning("Frame read failed — attempting reconnect")
                self._release_capture()
                continue

            self._frame_counter += 1
            self.stats.frames_captured = self._frame_counter
            self.stats.record_capture(capture_ms)

            # ── Enqueue with Drop-Oldest Policy ──────────────────────
            packet = FramePacket(
                frame=frame,
                frame_id=self._frame_counter,
                timestamp=time.time(),
                source_id=self.camera_id,
            )

            try:
                # Try to discard stale frame if queue is full
                self._frame_queue.get_nowait()
                self._drop_counter += 1
                self.stats.frames_dropped = self._drop_counter
                self.stats.total_drops = self._drop_counter

                # Log drops periodically
                if self._drop_counter % self._drop_log_interval == 0:
                    logger.debug(
                        "Dropped %d stale frames so far (pipeline slower than capture)",
                        self._drop_counter,
                    )
            except queue.Empty:
                pass  # Queue was empty, no need to discard

            self._frame_queue.put(packet)

        # ── Cleanup ──────────────────────────────────────────────────
        self._release_capture()
        self.stats.is_running = False
        logger.info(
            "FrameProducer stopped [%s] | captured=%d | dropped=%d",
            self.camera_id, self._frame_counter, self._drop_counter,
        )

    def stop(self) -> None:
        """Signal the producer thread to stop."""
        logger.info("Stopping FrameProducer [%s]...", self.camera_id)
        self._stop_event.set()

    def get_frame(self, timeout: float = 1.0) -> Optional[FramePacket]:
        """
        Retrieve the latest frame from the queue.

        Parameters
        ----------
        timeout : float
            Maximum seconds to wait for a frame.

        Returns
        -------
        FramePacket or None
            The most recent frame, or None if timeout expired.
        """
        try:
            return self._frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_frame_nowait(self) -> Optional[FramePacket]:
        """Non-blocking frame retrieval."""
        try:
            return self._frame_queue.get_nowait()
        except queue.Empty:
            return None

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    @property
    def queue_size(self) -> int:
        return self._frame_queue.qsize()

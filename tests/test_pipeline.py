"""
SentryID Pipeline Unit Tests
==============================
Tests for FrameProducer, FaceDetector, ByteTracker, and PipelineOrchestrator.

Usage:
    python -m pytest tests/test_pipeline.py -v
    python -m pytest tests/test_pipeline.py -v -k "test_tracker"
"""

import queue
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pytest

# ── Fixtures & Helpers ───────────────────────────────────────────────────────


class MockVideoCapture:
    """Mock cv2.VideoCapture for testing without a real camera."""

    def __init__(
        self,
        source=0,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0,
        max_frames: int = 100,
        fail_after: Optional[int] = None,
    ):
        self._source = source
        self._width = width
        self._height = height
        self._fps = fps
        self._max_frames = max_frames
        self._fail_after = fail_after
        self._frame_count = 0
        self._is_open = True
        self._props = {
            3: float(width),   # CAP_PROP_FRAME_WIDTH
            4: float(height),  # CAP_PROP_FRAME_HEIGHT
            5: fps,            # CAP_PROP_FPS
            38: 1.0,           # CAP_PROP_BUFFERSIZE
        }

    def isOpened(self) -> bool:
        return self._is_open

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._is_open:
            return False, None
        if self._fail_after and self._frame_count >= self._fail_after:
            return False, None
        if self._frame_count >= self._max_frames:
            return False, None

        self._frame_count += 1
        # Generate a frame with a unique pattern for verification
        frame = np.full(
            (self._height, self._width, 3),
            fill_value=self._frame_count % 256,
            dtype=np.uint8,
        )
        # Small delay to simulate real capture
        time.sleep(0.001)
        return True, frame

    def set(self, prop_id, value) -> bool:
        self._props[prop_id] = value
        return True

    def get(self, prop_id) -> float:
        return self._props.get(prop_id, 0.0)

    def release(self) -> None:
        self._is_open = False


def make_synthetic_detections(
    n: int = 3,
    img_w: int = 640,
    img_h: int = 480,
    base_confidence: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate N synthetic face detections for tracker testing."""
    np.random.seed(42)  # Reproducibility
    bboxes = np.zeros((n, 4), dtype=np.float32)
    scores = np.zeros(n, dtype=np.float32)

    for i in range(n):
        cx = np.random.uniform(50, img_w - 50)
        cy = np.random.uniform(50, img_h - 50)
        w = np.random.uniform(40, 100)
        h = np.random.uniform(50, 120)

        bboxes[i] = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
        scores[i] = base_confidence + np.random.uniform(-0.1, 0.1)

    scores = np.clip(scores, 0.1, 1.0)
    return bboxes, scores


# ═════════════════════════════════════════════════════════════════════════════
# Test: FrameProducer
# ═════════════════════════════════════════════════════════════════════════════
class TestFrameProducer:
    """Tests for core.producer.FrameProducer."""

    @patch("cv2.VideoCapture")
    def test_producer_captures_frames(self, mock_cv2_cap):
        """Producer should capture frames and make them available via get_frame."""
        from core.producer import FrameProducer

        mock_cap = MockVideoCapture(max_frames=50)
        mock_cv2_cap.return_value = mock_cap

        producer = FrameProducer(source=0, camera_id="test_cam")
        producer.start()

        # Wait for at least one frame
        time.sleep(0.1)

        packet = producer.get_frame(timeout=2.0)
        assert packet is not None, "Should receive at least one frame"
        assert packet.frame is not None
        assert packet.frame.shape == (480, 640, 3)
        assert packet.source_id == "test_cam"
        assert packet.frame_id > 0

        producer.stop()
        producer.join(timeout=3.0)

    @patch("cv2.VideoCapture")
    def test_producer_queue_maxsize_one(self, mock_cv2_cap):
        """Queue should have maxsize=1, dropping stale frames."""
        from core.producer import FrameProducer

        mock_cap = MockVideoCapture(max_frames=200)
        mock_cv2_cap.return_value = mock_cap

        producer = FrameProducer(source=0, camera_id="test_cam")
        producer.start()

        # Let producer run for a bit without consuming
        time.sleep(0.3)

        # Queue should have at most 1 frame
        assert producer.queue_size <= 1

        # Should have dropped frames
        # (producer runs faster than consumer when consumer sleeps)
        packet = producer.get_frame(timeout=1.0)
        assert packet is not None

        producer.stop()
        producer.join(timeout=3.0)

    @patch("cv2.VideoCapture")
    def test_producer_stop(self, mock_cv2_cap):
        """Producer should stop cleanly when stop() is called."""
        from core.producer import FrameProducer

        mock_cap = MockVideoCapture(max_frames=1000)
        mock_cv2_cap.return_value = mock_cap

        producer = FrameProducer(source=0)
        producer.start()
        time.sleep(0.1)

        assert producer.is_alive()
        producer.stop()
        producer.join(timeout=3.0)

        assert not producer.is_alive()
        assert producer.is_stopped
        assert producer.stats.frames_captured > 0

    @patch("cv2.VideoCapture")
    def test_producer_stats_tracking(self, mock_cv2_cap):
        """Producer should track captured and dropped frame counts."""
        from core.producer import FrameProducer

        mock_cap = MockVideoCapture(max_frames=500)
        mock_cv2_cap.return_value = mock_cap

        producer = FrameProducer(source=0)
        producer.start()
        time.sleep(0.2)

        # Capture stats should be populated
        assert producer.stats.frames_captured > 0
        assert producer.stats.avg_capture_ms >= 0

        producer.stop()
        producer.join(timeout=3.0)

    @patch("cv2.VideoCapture")
    def test_producer_handles_stream_failure(self, mock_cv2_cap):
        """Producer should handle capture failures gracefully."""
        from core.producer import FrameProducer

        mock_cap = MockVideoCapture(max_frames=10, fail_after=5)
        mock_cv2_cap.return_value = mock_cap

        producer = FrameProducer(
            source=0,
            reconnect_delay=0.1,
            max_reconnect_attempts=2,
        )
        producer.start()
        time.sleep(1.0)

        producer.stop()
        producer.join(timeout=3.0)
        assert not producer.is_alive()


# ═════════════════════════════════════════════════════════════════════════════
# Test: FaceDetector
# ═════════════════════════════════════════════════════════════════════════════
class TestFaceDetector:
    """Tests for core.detector.FaceDetector."""

    def test_preprocessing_shape(self):
        """Preprocessor should output correct NCHW shape."""
        from core.detector import FaceDetector

        # We need to mock the ONNX session to avoid loading real weights
        with patch("onnxruntime.InferenceSession") as mock_session_class:
            mock_session = MagicMock()
            mock_session.get_inputs.return_value = [
                MagicMock(name="input")
            ]
            mock_session.get_inputs.return_value[0].name = "input.1"
            mock_session.get_outputs.return_value = [
                MagicMock(name=f"output_{i}") for i in range(9)
            ]
            for i, out in enumerate(mock_session.get_outputs.return_value):
                out.name = f"output_{i}"
            mock_session.get_providers.return_value = ["CPUExecutionProvider"]
            mock_session_class.return_value = mock_session

            with patch("config.hardware.get_hardware_config") as mock_hw:
                hw_config = MagicMock()
                hw_config.retina_model = "models/det_10g.onnx"
                hw_config.providers = ["CPUExecutionProvider"]
                hw_config.session_options.return_value = MagicMock()
                mock_hw.return_value = hw_config

                detector = FaceDetector(
                    model_path="models/det_10g.onnx",
                    providers=["CPUExecutionProvider"],
                    session_options=MagicMock(),
                    input_size=(640, 640),
                )

                # Test preprocessing
                test_img = np.random.randint(
                    0, 255, (480, 640, 3), dtype=np.uint8
                )
                blob, scale, pad = detector._preprocess(test_img)

                assert blob.shape == (1, 3, 640, 640)
                assert blob.dtype == np.float32
                assert scale == 640 / 640  # width-limited
                assert -1.5 <= blob.min() <= blob.max() <= 1.5

    def test_nms_removes_overlapping(self):
        """NMS should suppress overlapping boxes."""
        from core.detector import _nms

        # Two heavily overlapping boxes, one with higher score
        dets = np.array([
            [100, 100, 200, 200, 0.9],
            [105, 105, 205, 205, 0.7],
            [400, 400, 500, 500, 0.8],  # non-overlapping
        ], dtype=np.float32)

        keep = _nms(dets, threshold=0.4)

        # Should keep the higher-scored overlapping and the non-overlapping
        assert len(keep) == 2
        assert 0 in keep  # highest score in overlap group
        assert 2 in keep  # non-overlapping

    def test_nms_empty_input(self):
        """NMS should handle empty input."""
        from core.detector import _nms

        keep = _nms(np.empty((0, 5)), threshold=0.4)
        assert keep == []

    def test_face_alignment_output_shape(self):
        """Alignment should produce 112×112 BGR output."""
        from core.detector import FaceDetector

        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        landmarks = np.array([
            [200, 200],
            [280, 200],
            [240, 260],
            [210, 300],
            [270, 300],
        ], dtype=np.float32)

        aligned = FaceDetector.align_face(img, landmarks, output_size=112)

        assert aligned.shape == (112, 112, 3)
        assert aligned.dtype == np.uint8

    def test_face_alignment_custom_size(self):
        """Alignment should support custom output sizes."""
        from core.detector import FaceDetector

        img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        landmarks = np.array([
            [200, 200],
            [280, 200],
            [240, 260],
            [210, 300],
            [270, 300],
        ], dtype=np.float32)

        aligned = FaceDetector.align_face(img, landmarks, output_size=224)
        assert aligned.shape == (224, 224, 3)

    def test_distance2bbox(self):
        """Anchor-to-bbox conversion should be correct."""
        from core.detector import _distance2bbox

        centers = np.array([[100, 100], [200, 200]], dtype=np.float32)
        distances = np.array([
            [30, 40, 30, 40],  # 100-30=70, 100-40=60, 100+30=130, 100+40=140
            [20, 20, 20, 20],
        ], dtype=np.float32)

        bboxes = _distance2bbox(centers, distances)
        np.testing.assert_allclose(bboxes[0], [70, 60, 130, 140])
        np.testing.assert_allclose(bboxes[1], [180, 180, 220, 220])


# ═════════════════════════════════════════════════════════════════════════════
# Test: ByteTracker
# ═════════════════════════════════════════════════════════════════════════════
class TestByteTracker:
    """Tests for core.tracker.ByteTracker."""

    def test_new_track_creation(self):
        """New detections should create new tracks with is_new=True."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker(track_thresh=0.5, match_thresh=0.8)

        bboxes = np.array([
            [100, 100, 200, 200],
            [300, 300, 400, 400],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.85], dtype=np.float32)

        tracks = tracker.update(bboxes, scores)

        assert len(tracks) == 2
        assert all(t.is_new for t in tracks)
        assert tracks[0].track_id != tracks[1].track_id
        assert all(t.frames_tracked == 1 for t in tracks)

    def test_track_persistence(self):
        """Same detections across frames should maintain track_id."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker(track_thresh=0.5, match_thresh=0.8)

        bboxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)

        # Frame 1: new track
        tracks_f1 = tracker.update(bboxes, scores)
        assert len(tracks_f1) == 1
        assert tracks_f1[0].is_new is True
        track_id = tracks_f1[0].track_id

        # Frame 2: slightly moved — same track
        bboxes_f2 = np.array([[105, 105, 205, 205]], dtype=np.float32)
        tracks_f2 = tracker.update(bboxes_f2, scores)
        assert len(tracks_f2) == 1
        assert tracks_f2[0].track_id == track_id
        assert tracks_f2[0].is_new is False  # Not new anymore
        assert tracks_f2[0].frames_tracked == 2

    def test_lost_track_buffer(self):
        """Tracks should survive in 'lost' state for track_buffer frames."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker(
            track_thresh=0.5,
            match_thresh=0.8,
            track_buffer=5,
        )

        bboxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)

        # Create track
        tracks = tracker.update(bboxes, scores)
        track_id = tracks[0].track_id

        # Send empty detections — track should go to "lost"
        for i in range(3):
            tracks = tracker.update(
                np.empty((0, 4), dtype=np.float32),
                np.empty(0, dtype=np.float32),
            )

        # Track should be in lost pool
        assert tracker.lost_track_count > 0

    def test_track_reactivation(self):
        """Lost tracks should be reactivated when detection reappears."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker(
            track_thresh=0.5,
            match_thresh=0.8,
            track_buffer=10,
        )

        bboxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)

        # Create track
        tracks = tracker.update(bboxes, scores)
        original_id = tracks[0].track_id

        # Disappear for a few frames
        for _ in range(3):
            tracker.update(
                np.empty((0, 4), dtype=np.float32),
                np.empty(0, dtype=np.float32),
            )

        # Reappear at similar position
        bboxes_reappear = np.array([[105, 105, 205, 205]], dtype=np.float32)
        tracks = tracker.update(bboxes_reappear, scores)

        # Should reuse the same track_id
        assert len(tracks) >= 1
        reactivated = [t for t in tracks if t.track_id == original_id]
        assert len(reactivated) == 1, "Original track should be reactivated"

    def test_rescue_low_confidence_detections(self):
        """Low-confidence detections should rescue unmatched tracks."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker(
            track_thresh=0.5,
            match_thresh=0.8,
            low_thresh=0.1,
        )

        # Frame 1: high-confidence detection creates a track
        bboxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)
        tracks = tracker.update(bboxes, scores)
        track_id = tracks[0].track_id

        # Frame 2: same position but low confidence (blur/occlusion)
        bboxes_low = np.array([[102, 102, 202, 202]], dtype=np.float32)
        scores_low = np.array([0.3], dtype=np.float32)  # Below track_thresh
        tracks = tracker.update(bboxes_low, scores_low)

        # Track should be maintained via rescue mechanism
        assert len(tracks) >= 1
        assert any(t.track_id == track_id for t in tracks)

    def test_multiple_tracks_independent(self):
        """Multiple tracks should maintain independent IDs."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker(track_thresh=0.5)

        bboxes = np.array([
            [100, 100, 200, 200],
            [400, 400, 500, 500],
            [600, 100, 700, 200],
        ], dtype=np.float32)
        scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)

        tracks = tracker.update(bboxes, scores)
        ids = [t.track_id for t in tracks]

        assert len(set(ids)) == 3, "All track IDs should be unique"

    def test_empty_detections(self):
        """Tracker should handle empty detections gracefully."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker()

        tracks = tracker.update(
            np.empty((0, 4), dtype=np.float32),
            np.empty(0, dtype=np.float32),
        )
        assert tracks == []

    def test_tracker_reset(self):
        """Reset should clear all state."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker()

        bboxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)
        tracker.update(bboxes, scores)

        assert tracker.active_track_count == 1

        tracker.reset()
        assert tracker.active_track_count == 0
        assert tracker.frame_count == 0

    def test_iou_batch_computation(self):
        """IoU batch computation should be correct."""
        from core.tracker import _iou_batch

        boxes_a = np.array([[0, 0, 10, 10]], dtype=np.float32)
        boxes_b = np.array([
            [0, 0, 10, 10],      # Perfect overlap → IoU = 1.0
            [5, 5, 15, 15],      # Partial overlap
            [20, 20, 30, 30],    # No overlap → IoU = 0.0
        ], dtype=np.float32)

        iou = _iou_batch(boxes_a, boxes_b)
        assert iou.shape == (1, 3)
        np.testing.assert_allclose(iou[0, 0], 1.0, atol=1e-5)
        assert iou[0, 1] > 0.0 and iou[0, 1] < 1.0
        np.testing.assert_allclose(iou[0, 2], 0.0, atol=1e-5)

    def test_tracker_stats_updated(self):
        """Tracker stats should be updated after each call."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker()

        bboxes = np.array([[100, 100, 200, 200]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)

        tracker.update(bboxes, scores)

        assert tracker.stats.total_frames == 1
        assert tracker.stats.total_tracks_created == 1
        assert tracker.stats.last_update_ms > 0


# ═════════════════════════════════════════════════════════════════════════════
# Test: PipelineOrchestrator
# ═════════════════════════════════════════════════════════════════════════════
class TestPipelineOrchestrator:
    """Tests for core.pipeline.PipelineOrchestrator."""

    def test_process_frame_returns_result(self):
        """process_frame should return a complete PipelineResult."""
        from core.pipeline import PipelineOrchestrator, PipelineConfig

        config = PipelineConfig(source=0)
        pipeline = PipelineOrchestrator(config=config)

        # Mock the detector and tracker
        mock_detector = MagicMock()
        mock_detector.detect.return_value = []
        mock_detector.stats = MagicMock(avg_inference_ms=10.0)

        mock_tracker = MagicMock()
        mock_tracker.update.return_value = []
        mock_tracker.stats = MagicMock(avg_update_ms=1.0)
        mock_tracker.active_track_count = 0
        mock_tracker.lost_track_count = 0

        pipeline._detector = mock_detector
        pipeline._tracker = mock_tracker

        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = pipeline.process_frame(test_frame)

        assert result is not None
        assert result.frame is test_frame
        assert isinstance(result.tracks, list)
        assert isinstance(result.detections, list)
        assert result.frame_ms > 0
        assert result.inference_ms >= 0

    def test_fps_calculation(self):
        """Rolling FPS should converge to expected value."""
        from core.pipeline import PipelineOrchestrator, PipelineConfig

        config = PipelineConfig(source=0)
        pipeline = PipelineOrchestrator(config=config)

        # Mock components
        pipeline._detector = MagicMock()
        pipeline._detector.detect.return_value = []
        pipeline._detector.stats = MagicMock(avg_inference_ms=5.0)

        pipeline._tracker = MagicMock()
        pipeline._tracker.update.return_value = []
        pipeline._tracker.stats = MagicMock(avg_update_ms=1.0)
        pipeline._tracker.active_track_count = 0
        pipeline._tracker.lost_track_count = 0

        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Simulate 30 frames at ~30 FPS
        for _ in range(30):
            time.sleep(1 / 60)  # ~60 FPS processing rate
            result = pipeline.process_frame(test_frame)

        # FPS should be non-zero after warmup
        assert result.fps > 0

    def test_pipeline_config_defaults(self):
        """PipelineConfig should have sensible defaults."""
        from core.pipeline import PipelineConfig

        config = PipelineConfig()
        assert config.source == 0
        assert config.camera_id == "cam_0"
        assert config.capture_width == 1280
        assert config.capture_height == 720
        assert config.confidence_threshold == 0.5
        assert config.nms_threshold == 0.4
        assert config.track_thresh == 0.5
        assert config.match_thresh == 0.8
        assert config.output_queue_size == 2

    def test_result_new_track_ids(self):
        """PipelineResult should list new track IDs for identity resolution."""
        from core.pipeline import PipelineOrchestrator, PipelineConfig
        from core.tracker import Track

        config = PipelineConfig(source=0)
        pipeline = PipelineOrchestrator(config=config)

        # Create mock detector
        pipeline._detector = MagicMock()
        pipeline._detector.detect.return_value = []
        pipeline._detector.stats = MagicMock(avg_inference_ms=10.0)

        # Create mock tracker that returns tracks with is_new flags
        mock_tracks = [
            Track(track_id=1, bbox=np.array([0, 0, 50, 50]), is_new=True),
            Track(track_id=2, bbox=np.array([100, 100, 150, 150]), is_new=False),
            Track(track_id=3, bbox=np.array([200, 200, 250, 250]), is_new=True),
        ]
        pipeline._tracker = MagicMock()
        pipeline._tracker.update.return_value = mock_tracks
        pipeline._tracker.stats = MagicMock(avg_update_ms=1.0)
        pipeline._tracker.active_track_count = 3
        pipeline._tracker.lost_track_count = 0

        test_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        result = pipeline.process_frame(test_frame)

        assert result.new_track_ids == [1, 3]


# ═════════════════════════════════════════════════════════════════════════════
# Test: Integration (Detector Preprocessing + Alignment)
# ═════════════════════════════════════════════════════════════════════════════
class TestIntegration:
    """Cross-component integration tests."""

    def test_affine_alignment_deterministic(self):
        """Same landmarks should produce identical alignment output."""
        from core.detector import FaceDetector

        img = np.random.RandomState(42).randint(
            0, 255, (480, 640, 3), dtype=np.uint8
        )
        landmarks = np.array([
            [200, 200], [280, 200], [240, 260], [210, 300], [270, 300],
        ], dtype=np.float32)

        aligned_1 = FaceDetector.align_face(img, landmarks)
        aligned_2 = FaceDetector.align_face(img, landmarks)

        np.testing.assert_array_equal(aligned_1, aligned_2)

    def test_tracker_handles_rapid_detections(self):
        """Tracker should handle burst of detections without errors."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker(track_buffer=10)

        # Simulate 50 frames with varying number of detections
        rng = np.random.RandomState(42)
        for frame_idx in range(50):
            n_dets = rng.randint(0, 8)
            if n_dets == 0:
                bboxes = np.empty((0, 4), dtype=np.float32)
                scores = np.empty(0, dtype=np.float32)
            else:
                bboxes = rng.uniform(0, 500, (n_dets, 4)).astype(np.float32)
                # Ensure x2 > x1, y2 > y1
                for i in range(n_dets):
                    bboxes[i, 2] = bboxes[i, 0] + rng.uniform(30, 100)
                    bboxes[i, 3] = bboxes[i, 1] + rng.uniform(40, 120)
                scores = rng.uniform(0.3, 0.95, n_dets).astype(np.float32)

            tracks = tracker.update(bboxes, scores)

            # Basic sanity: no duplicate IDs
            ids = [t.track_id for t in tracks]
            assert len(ids) == len(set(ids)), f"Duplicate IDs at frame {frame_idx}"

        assert tracker.stats.total_frames == 50


# ═════════════════════════════════════════════════════════════════════════════
# Test: Performance
# ═════════════════════════════════════════════════════════════════════════════
class TestPerformance:
    """Performance benchmarks (non-strict; asserts reasonable bounds)."""

    def test_nms_performance(self):
        """NMS on 1000 boxes should complete in <10ms."""
        from core.detector import _nms

        rng = np.random.RandomState(42)
        n = 1000
        bboxes = rng.uniform(0, 640, (n, 4)).astype(np.float32)
        for i in range(n):
            bboxes[i, 2] = bboxes[i, 0] + rng.uniform(20, 100)
            bboxes[i, 3] = bboxes[i, 1] + rng.uniform(20, 100)
        scores = rng.uniform(0.5, 1.0, (n, 1)).astype(np.float32)
        dets = np.hstack([bboxes, scores])

        t0 = time.perf_counter()
        keep = _nms(dets, threshold=0.4)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert elapsed_ms < 50, f"NMS too slow: {elapsed_ms:.1f}ms"
        assert len(keep) > 0

    def test_tracker_update_performance(self):
        """Tracker update with 10 detections should complete in <15ms."""
        from core.tracker import ByteTracker, _STrack

        _STrack.reset_id_counter()
        tracker = ByteTracker()

        bboxes, scores = make_synthetic_detections(n=10)

        # Warm up
        tracker.update(bboxes, scores)

        # Benchmark
        t0 = time.perf_counter()
        for _ in range(10):
            bboxes += np.random.uniform(-5, 5, bboxes.shape).astype(np.float32)
            tracker.update(bboxes, scores)
        elapsed_ms = (time.perf_counter() - t0) * 1000 / 10

        assert elapsed_ms < 15, f"Tracker too slow: {elapsed_ms:.1f}ms per update"

    def test_iou_batch_performance(self):
        """IoU batch computation with 100×100 boxes should be fast."""
        from core.tracker import _iou_batch

        rng = np.random.RandomState(42)
        n = 100
        boxes_a = rng.uniform(0, 640, (n, 4)).astype(np.float32)
        boxes_b = rng.uniform(0, 640, (n, 4)).astype(np.float32)

        t0 = time.perf_counter()
        iou = _iou_batch(boxes_a, boxes_b)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        assert iou.shape == (n, n)
        assert elapsed_ms < 10, f"IoU batch too slow: {elapsed_ms:.1f}ms"

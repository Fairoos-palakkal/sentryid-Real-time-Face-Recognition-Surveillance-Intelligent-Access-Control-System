# SentryID Core Vision Pipeline Package
#
# Phase 2 — Detection & Tracking:
#   - FrameProducer:  Threaded frame grabber with drop-oldest queue
#   - FaceDetector:   RetinaFace ONNX wrapper with 5-point alignment
#   - ByteTracker:    Multi-object tracker with two-stage association
#
# Phase 3 — Recognition & Identity:
#   - ArcFaceRecognizer:     ArcFace ONNX wrapper for 512-d embeddings
#   - EmbeddingGallery:      FAISS-backed identity gallery
#   - IdentityStateMachine:  PENDING → VERIFYING → LOCKED lifecycle
#
# Orchestration:
#   - PipelineOrchestrator:  Ties everything together

from core.producer import FrameProducer, FramePacket, ProducerStats
from core.detector import FaceDetector, Detection, DetectorStats
from core.tracker import ByteTracker, Track, TrackerStats
from core.recognizer import ArcFaceRecognizer, EmbeddingResult, RecognizerStats
from core.gallery import EmbeddingGallery, GalleryEntry, SearchResult, GalleryStats
from core.state_machine import (
    IdentityStateMachine,
    IdentityState,
    IdentityStatus,
    AttendanceLogger,
)
from core.pipeline import (
    PipelineOrchestrator,
    PipelineResult,
    PipelineConfig,
    PipelineStats,
)

__all__ = [
    # Phase 2
    "FrameProducer",
    "FramePacket",
    "ProducerStats",
    "FaceDetector",
    "Detection",
    "DetectorStats",
    "ByteTracker",
    "Track",
    "TrackerStats",
    # Phase 3
    "ArcFaceRecognizer",
    "EmbeddingResult",
    "RecognizerStats",
    "EmbeddingGallery",
    "GalleryEntry",
    "SearchResult",
    "GalleryStats",
    "IdentityStateMachine",
    "IdentityState",
    "IdentityStatus",
    "AttendanceLogger",
    # Orchestration
    "PipelineOrchestrator",
    "PipelineResult",
    "PipelineConfig",
    "PipelineStats",
]

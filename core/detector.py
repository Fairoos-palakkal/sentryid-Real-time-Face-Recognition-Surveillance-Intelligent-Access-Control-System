"""
SentryID Face Detector — RetinaFace ONNX Wrapper
==================================================
Production-grade face detection with 5-point landmark alignment.
Loads det_10g.onnx via ONNX Runtime with hardware-aware provider
selection from config/hardware.py.

Pipeline Position:
    FrameProducer → [FaceDetector] → ByteTracker → Recognizer

Features:
    - 640×640 input preprocessing (resize + normalize to [-1,1] + NCHW)
    - Multi-scale anchor-free decoding (stride 8/16/32)
    - NMS with IoU threshold 0.4
    - 5-point face alignment (affine warp to 112×112 for ArcFace)
    - Per-call inference profiling via time.perf_counter
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger("sentryid.detector")

# ── Standard ArcFace Alignment Template ──────────────────────────────────────
# 5-point destination landmarks for 112×112 aligned crop
# Order: left_eye, right_eye, nose, left_mouth, right_mouth
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# ── RetinaFace Anchor Configuration ──────────────────────────────────────────
# det_10g uses anchor-free detection at 3 feature map scales
_FEAT_STRIDE_FPN = [8, 16, 32]
_NUM_ANCHORS = 2  # anchors per location per stride


# ── Data Classes ─────────────────────────────────────────────────────────────
@dataclass
class Detection:
    """Single face detection result."""
    bbox: np.ndarray            # [x1, y1, x2, y2] in original image coords
    landmarks: np.ndarray       # (5, 2) facial landmarks in original image coords
    confidence: float           # detection confidence score
    aligned_face: Optional[np.ndarray] = field(default=None, repr=False)
    # 112×112 aligned crop (populated by align_face)

    @property
    def width(self) -> float:
        return float(self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return float(self.bbox[3] - self.bbox[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        cx = float(self.bbox[0] + self.bbox[2]) / 2
        cy = float(self.bbox[1] + self.bbox[3]) / 2
        return (cx, cy)


@dataclass
class DetectorStats:
    """Inference performance metrics for the detector."""
    total_calls: int = 0
    total_faces_detected: int = 0
    last_inference_ms: float = 0.0
    last_preprocess_ms: float = 0.0
    last_postprocess_ms: float = 0.0
    last_nms_ms: float = 0.0
    avg_inference_ms: float = 0.0
    _inference_times: list = field(default_factory=list, repr=False)

    def record(self, inference_ms: float) -> None:
        self._inference_times.append(inference_ms)
        if len(self._inference_times) > 60:
            self._inference_times = self._inference_times[-60:]
        self.avg_inference_ms = sum(self._inference_times) / len(self._inference_times)
        self.last_inference_ms = inference_ms
        self.total_calls += 1


# ── Utility Functions ────────────────────────────────────────────────────────
def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Convert center-distance format to bounding box [x1,y1,x2,y2]."""
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Convert center-distance format to keypoint coordinates."""
    num_points = distance.shape[1] // 2
    result = np.zeros((distance.shape[0], num_points, 2), dtype=np.float32)
    for i in range(num_points):
        result[:, i, 0] = points[:, 0] + distance[:, i * 2]
        result[:, i, 1] = points[:, 1] + distance[:, i * 2 + 1]
    return result


def _nms(dets: np.ndarray, threshold: float) -> List[int]:
    """
    Non-Maximum Suppression.

    Parameters
    ----------
    dets : np.ndarray
        (N, 5) array of [x1, y1, x2, y2, score]
    threshold : float
        IoU overlap threshold for suppression.

    Returns
    -------
    List[int]
        Indices of detections to keep.
    """
    if len(dets) == 0:
        return []

    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= threshold)[0]
        order = order[inds + 1]

    return keep


def estimate_affine_2d(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """
    Estimate a 2×3 affine transformation matrix from source to destination
    points using least-squares. This replaces cv2.estimateAffinePartial2D
    for consistency across OpenCV versions.

    Parameters
    ----------
    src : np.ndarray, shape (N, 2)
    dst : np.ndarray, shape (N, 2)

    Returns
    -------
    np.ndarray, shape (2, 3)
    """
    n = src.shape[0]
    # Build system: [x y 1 0 0 0; 0 0 0 x y 1] * [a b c d e f]^T = [u; v]
    A = np.zeros((2 * n, 6), dtype=np.float64)
    b = np.zeros(2 * n, dtype=np.float64)

    for i in range(n):
        A[2 * i, 0] = src[i, 0]
        A[2 * i, 1] = src[i, 1]
        A[2 * i, 2] = 1.0
        b[2 * i] = dst[i, 0]

        A[2 * i + 1, 3] = src[i, 0]
        A[2 * i + 1, 4] = src[i, 1]
        A[2 * i + 1, 5] = 1.0
        b[2 * i + 1] = dst[i, 1]

    # Least-squares solve
    result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    M = np.array([
        [result[0], result[1], result[2]],
        [result[3], result[4], result[5]],
    ], dtype=np.float64)
    return M


# ── Face Detector ────────────────────────────────────────────────────────────
class FaceDetector:
    """
    RetinaFace ONNX-based face detector.

    Loads the det_10g.onnx model, runs inference via ONNX Runtime
    with hardware-aware provider selection, and returns a list of
    Detection objects with bounding boxes, landmarks, and optional
    aligned face crops.

    Parameters
    ----------
    model_path : str or Path
        Path to the RetinaFace ONNX model file.
    providers : list of str, optional
        ONNX Runtime execution providers. Defaults come from HardwareConfig.
    session_options : ort.SessionOptions, optional
        Custom session options. Defaults come from HardwareConfig.
    input_size : tuple of int
        Model input resolution (width, height).
    confidence_threshold : float
        Minimum detection confidence to retain.
    nms_threshold : float
        IoU threshold for NMS.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        providers: Optional[List[str]] = None,
        session_options: Optional[object] = None,
        input_size: Tuple[int, int] = (640, 640),
        confidence_threshold: float = 0.5,
        nms_threshold: float = 0.4,
    ) -> None:
        import onnxruntime as ort
        from config.hardware import get_hardware_config

        self._hw = get_hardware_config()

        # Resolve model path from hardware config if not provided
        if model_path is None:
            model_path = self._hw.retina_model
        self._model_path = Path(model_path)

        # Resolve providers
        if providers is None:
            providers = self._hw.providers
        self._providers = providers

        # Resolve session options
        if session_options is None:
            session_options = self._hw.session_options()

        self._input_size = input_size  # (width, height)
        self._confidence_threshold = confidence_threshold
        self._nms_threshold = nms_threshold

        # Load model
        logger.info(
            "Loading RetinaFace: %s (providers=%s)",
            self._model_path.name, self._providers,
        )
        self._session = ort.InferenceSession(
            str(self._model_path),
            sess_options=session_options,
            providers=self._providers,
        )

        # Cache input/output names
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [o.name for o in self._session.get_outputs()]

        # Generate anchor centers once
        self._anchor_centers = self._build_anchor_centers()

        # Stats
        self.stats = DetectorStats()

        active = self._session.get_providers()
        logger.info(
            "RetinaFace loaded | active_provider=%s | input=%s | "
            "conf_thresh=%.2f | nms_thresh=%.2f",
            active[0] if active else "none",
            self._input_size,
            self._confidence_threshold,
            self._nms_threshold,
        )

    # ── Anchor Generation ────────────────────────────────────────────────
    def _build_anchor_centers(self) -> dict:
        """Pre-compute anchor center coordinates for each feature stride."""
        centers = {}
        input_h, input_w = self._input_size[1], self._input_size[0]

        for stride in _FEAT_STRIDE_FPN:
            feat_h = input_h // stride
            feat_w = input_w // stride

            # Create grid of anchor centers
            shift_x = np.arange(feat_w) * stride
            shift_y = np.arange(feat_h) * stride
            grid_x, grid_y = np.meshgrid(shift_x, shift_y)
            grid_points = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)

            # Repeat for number of anchors per position
            anchor_pts = np.repeat(grid_points, _NUM_ANCHORS, axis=0).astype(np.float32)
            centers[stride] = anchor_pts

        return centers

    # ── Preprocessing ────────────────────────────────────────────────────
    def _preprocess(self, img: np.ndarray) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Preprocess image for RetinaFace inference.

        Steps:
            1. Compute scale to fit into input_size while preserving aspect ratio
            2. Resize with letterboxing
            3. Normalize to [-1, 1] range
            4. Convert HWC → NCHW float32

        Returns
        -------
        blob : np.ndarray, shape (1, 3, H, W)
        scale : float, resize scale factor
        pad : (pad_h, pad_w), pixel padding added
        """
        t0 = time.perf_counter()

        img_h, img_w = img.shape[:2]
        target_w, target_h = self._input_size

        # Compute scale to fit image into input_size
        scale = min(target_w / img_w, target_h / img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)

        # Resize
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Create canvas and paste (letterbox)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
        canvas[:new_h, :new_w, :] = resized.astype(np.float32)

        # Normalize to [-1, 1]
        canvas = (canvas - 127.5) / 128.0

        # HWC → NCHW
        blob = canvas.transpose(2, 0, 1)[np.newaxis, :, :, :]
        blob = blob.astype(np.float32)

        self.stats.last_preprocess_ms = (time.perf_counter() - t0) * 1000
        return blob, scale, (0, 0)

    # ── Postprocessing ───────────────────────────────────────────────────
    def _postprocess(
        self,
        outputs: list,
        scale: float,
        img_shape: Tuple[int, int],
    ) -> List[Detection]:
        """
        Decode raw network outputs into Detection objects.

        The det_10g model outputs 9 tensors:
          - 3 score tensors  (one per stride 8/16/32)
          - 3 bbox tensors   (one per stride 8/16/32)
          - 3 kps tensors    (one per stride 8/16/32)

        Parameters
        ----------
        outputs : list of np.ndarray
        scale : float, preprocessing scale factor
        img_shape : (height, width) of original image

        Returns
        -------
        List[Detection]
        """
        t0 = time.perf_counter()

        all_scores = []
        all_bboxes = []
        all_kps = []

        # Decode each feature stride
        for idx, stride in enumerate(_FEAT_STRIDE_FPN):
            # Output order: scores, bboxes, keypoints (for each stride)
            score_idx = idx
            bbox_idx = idx + len(_FEAT_STRIDE_FPN)
            kps_idx = idx + 2 * len(_FEAT_STRIDE_FPN)

            scores = outputs[score_idx]
            bbox_deltas = outputs[bbox_idx]
            kps_deltas = outputs[kps_idx]

            # Reshape
            scores = scores.reshape(-1, 1)
            bbox_deltas = bbox_deltas.reshape(-1, 4)
            kps_deltas = kps_deltas.reshape(-1, 10)

            anchor_centers = self._anchor_centers[stride]

            # Only process valid anchors
            n = min(len(scores), len(anchor_centers))
            scores = scores[:n]
            bbox_deltas = bbox_deltas[:n]
            kps_deltas = kps_deltas[:n]
            centers = anchor_centers[:n]

            # Filter by confidence
            mask = scores[:, 0] >= self._confidence_threshold
            if not np.any(mask):
                continue

            scores_f = scores[mask]
            bbox_deltas_f = bbox_deltas[mask] * stride
            kps_deltas_f = kps_deltas[mask] * stride
            centers_f = centers[mask]

            # Decode bboxes
            bboxes = _distance2bbox(centers_f, bbox_deltas_f)

            # Decode keypoints
            kps = _distance2kps(centers_f, kps_deltas_f)

            all_scores.append(scores_f)
            all_bboxes.append(bboxes)
            all_kps.append(kps)

        if not all_scores:
            self.stats.last_postprocess_ms = (time.perf_counter() - t0) * 1000
            return []

        # Concatenate all strides
        scores_cat = np.concatenate(all_scores, axis=0)[:, 0]
        bboxes_cat = np.concatenate(all_bboxes, axis=0)
        kps_cat = np.concatenate(all_kps, axis=0)

        # Scale bboxes and keypoints back to original image
        bboxes_cat /= scale
        kps_cat /= scale

        # Clip to image bounds
        img_h, img_w = img_shape
        bboxes_cat[:, [0, 2]] = np.clip(bboxes_cat[:, [0, 2]], 0, img_w)
        bboxes_cat[:, [1, 3]] = np.clip(bboxes_cat[:, [1, 3]], 0, img_h)

        self.stats.last_postprocess_ms = (time.perf_counter() - t0) * 1000

        # NMS
        t_nms = time.perf_counter()
        dets_for_nms = np.hstack([bboxes_cat, scores_cat[:, np.newaxis]])
        keep = _nms(dets_for_nms, self._nms_threshold)
        self.stats.last_nms_ms = (time.perf_counter() - t_nms) * 1000

        # Build Detection objects
        detections = []
        for i in keep:
            det = Detection(
                bbox=bboxes_cat[i].astype(np.float32),
                landmarks=kps_cat[i].astype(np.float32),
                confidence=float(scores_cat[i]),
            )
            detections.append(det)

        self.stats.total_faces_detected += len(detections)
        return detections

    # ── Face Alignment ───────────────────────────────────────────────────
    @staticmethod
    def align_face(
        img: np.ndarray,
        landmarks: np.ndarray,
        output_size: int = 112,
    ) -> np.ndarray:
        """
        Align a face to the standard ArcFace template using an affine warp.

        Parameters
        ----------
        img : np.ndarray
            Original BGR image.
        landmarks : np.ndarray, shape (5, 2)
            Detected facial landmarks.
        output_size : int
            Size of the output aligned face crop.

        Returns
        -------
        np.ndarray
            Aligned face crop of shape (output_size, output_size, 3).
        """
        src_pts = landmarks.astype(np.float32)
        dst_pts = ARCFACE_DST.copy()

        # Scale dst points if output_size differs from 112
        if output_size != 112:
            scale = output_size / 112.0
            dst_pts *= scale

        # Estimate affine transform
        M = estimate_affine_2d(src_pts, dst_pts)

        # Apply warp
        aligned = cv2.warpAffine(
            img,
            M,
            (output_size, output_size),
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned

    # ── Main Inference ───────────────────────────────────────────────────
    def detect(
        self,
        img: np.ndarray,
        align: bool = True,
    ) -> List[Detection]:
        """
        Run face detection on an image.

        Parameters
        ----------
        img : np.ndarray
            BGR image (any resolution — will be preprocessed).
        align : bool
            Whether to compute aligned face crops for each detection.

        Returns
        -------
        List[Detection]
            Detected faces with bboxes, landmarks, and optionally aligned crops.
        """
        t_total = time.perf_counter()

        # Preprocess
        blob, scale, _pad = self._preprocess(img)

        # Inference
        t_infer = time.perf_counter()
        outputs = self._session.run(self._output_names, {self._input_name: blob})
        infer_ms = (time.perf_counter() - t_infer) * 1000

        # Postprocess
        detections = self._postprocess(outputs, scale, img.shape[:2])

        # Align faces if requested
        if align:
            for det in detections:
                det.aligned_face = self.align_face(img, det.landmarks)

        total_ms = (time.perf_counter() - t_total) * 1000
        self.stats.record(total_ms)

        if detections:
            logger.debug(
                "Detected %d faces in %.1fms (infer=%.1fms, pre=%.1fms, "
                "post=%.1fms, nms=%.1fms)",
                len(detections),
                total_ms,
                infer_ms,
                self.stats.last_preprocess_ms,
                self.stats.last_postprocess_ms,
                self.stats.last_nms_ms,
            )

        return detections

    def detect_raw(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Run detection and return raw arrays (for ByteTrack integration).

        Returns
        -------
        bboxes : np.ndarray, shape (N, 4)
        scores : np.ndarray, shape (N,)
        landmarks : np.ndarray, shape (N, 5, 2)
        """
        detections = self.detect(img, align=False)
        if not detections:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
            )

        bboxes = np.array([d.bbox for d in detections], dtype=np.float32)
        scores = np.array([d.confidence for d in detections], dtype=np.float32)
        lmks = np.array([d.landmarks for d in detections], dtype=np.float32)

        return bboxes, scores, lmks

    @property
    def input_size(self) -> Tuple[int, int]:
        return self._input_size

    @property
    def model_path(self) -> Path:
        return self._model_path

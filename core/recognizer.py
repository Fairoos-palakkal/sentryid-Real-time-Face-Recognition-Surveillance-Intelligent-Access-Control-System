"""
SentryID ArcFace Recognizer — ONNX Wrapper
=============================================
Loads w600k_r50.onnx via ONNX Runtime with hardware-aware provider
selection. Generates 512-d L2-normalized face embeddings from aligned
112×112 face crops.

Pipeline Position:
    FaceDetector (aligned crop) → [ArcFaceRecognizer] → FAISS Gallery

Features:
    - 112×112 BGR input → normalize [-1,1] → NCHW → 512-d embedding
    - L2 normalization for cosine similarity compatibility
    - Batch processing for multi-face frames
    - Per-call inference profiling
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger("sentryid.recognizer")


# ── Data Classes ─────────────────────────────────────────────────────────────
@dataclass
class EmbeddingResult:
    """Single face embedding with metadata."""
    embedding: np.ndarray       # (512,) L2-normalized float32
    inference_ms: float = 0.0
    norm_before: float = 0.0    # L2 norm before normalization (sanity check)


@dataclass
class RecognizerStats:
    """Inference performance metrics."""
    total_calls: int = 0
    total_embeddings: int = 0
    last_inference_ms: float = 0.0
    last_preprocess_ms: float = 0.0
    avg_inference_ms: float = 0.0
    _inference_times: list = field(default_factory=list, repr=False)

    def record(self, inference_ms: float, batch_size: int = 1) -> None:
        self._inference_times.append(inference_ms)
        if len(self._inference_times) > 60:
            self._inference_times = self._inference_times[-60:]
        self.avg_inference_ms = sum(self._inference_times) / len(self._inference_times)
        self.last_inference_ms = inference_ms
        self.total_calls += 1
        self.total_embeddings += batch_size


# ── ArcFace Recognizer ───────────────────────────────────────────────────────
class ArcFaceRecognizer:
    """
    ArcFace face recognition model (w600k_r50) via ONNX Runtime.

    Takes aligned 112×112 face crops from the detector's alignment step
    and produces 512-d L2-normalized embeddings suitable for cosine
    similarity search via FAISS.

    Parameters
    ----------
    model_path : str or Path, optional
        Path to the ArcFace ONNX model. Defaults from HardwareConfig.
    providers : list of str, optional
        ONNX Runtime execution providers. Defaults from HardwareConfig.
    session_options : object, optional
        Custom ONNX Runtime session options. Defaults from HardwareConfig.
    input_size : int
        Expected input face crop size (default 112).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        providers: Optional[List[str]] = None,
        session_options: Optional[object] = None,
        input_size: int = 112,
    ) -> None:
        import onnxruntime as ort
        from config.hardware import get_hardware_config

        self._hw = get_hardware_config()

        # Resolve model path
        if model_path is None:
            model_path = self._hw.arcface_model
        self._model_path = Path(model_path)

        # Resolve providers
        if providers is None:
            providers = self._hw.providers
        self._providers = providers

        # Resolve session options
        if session_options is None:
            session_options = self._hw.session_options()

        self._input_size = input_size

        # Load model
        logger.info(
            "Loading ArcFace: %s (providers=%s)",
            self._model_path.name, self._providers,
        )
        self._session = ort.InferenceSession(
            str(self._model_path),
            sess_options=session_options,
            providers=self._providers,
        )

        # Cache I/O names
        self._input_name = self._session.get_inputs()[0].name
        self._output_names = [o.name for o in self._session.get_outputs()]

        # Inspect model
        inp = self._session.get_inputs()[0]
        out = self._session.get_outputs()[0]
        self._embedding_dim = out.shape[-1] if out.shape else 512

        # Stats
        self.stats = RecognizerStats()

        active = self._session.get_providers()
        logger.info(
            "ArcFace loaded | active_provider=%s | input=%s | "
            "embedding_dim=%d",
            active[0] if active else "none",
            inp.shape,
            self._embedding_dim,
        )

    # ── Preprocessing ────────────────────────────────────────────────────
    def _preprocess_single(self, face_crop: np.ndarray) -> np.ndarray:
        """
        Preprocess a single aligned face crop for ArcFace inference.

        Steps:
            1. Ensure correct size (112×112)
            2. Convert BGR to RGB (ArcFace expects RGB)
            3. Normalize to [-1, 1]
            4. Transpose HWC → CHW

        Parameters
        ----------
        face_crop : np.ndarray
            Aligned face crop, shape (112, 112, 3), dtype uint8, BGR.

        Returns
        -------
        np.ndarray, shape (3, 112, 112), dtype float32
        """
        import cv2

        # Resize if needed
        h, w = face_crop.shape[:2]
        if h != self._input_size or w != self._input_size:
            face_crop = cv2.resize(
                face_crop,
                (self._input_size, self._input_size),
                interpolation=cv2.INTER_LINEAR,
            )

        # BGR → RGB
        img = face_crop[:, :, ::-1].copy()

        # Normalize to [-1, 1]
        img = img.astype(np.float32)
        img = (img - 127.5) / 127.5

        # HWC → CHW
        img = img.transpose(2, 0, 1)

        return img

    def _preprocess_batch(self, crops: List[np.ndarray]) -> np.ndarray:
        """
        Preprocess a batch of aligned face crops.

        Returns
        -------
        np.ndarray, shape (N, 3, 112, 112), dtype float32
        """
        t0 = time.perf_counter()
        batch = np.stack([self._preprocess_single(c) for c in crops], axis=0)
        self.stats.last_preprocess_ms = (time.perf_counter() - t0) * 1000
        return batch

    # ── L2 Normalization ─────────────────────────────────────────────────
    @staticmethod
    def _l2_normalize(embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        L2-normalize embeddings for cosine similarity via inner product.

        Parameters
        ----------
        embeddings : np.ndarray, shape (N, D)

        Returns
        -------
        normalized : np.ndarray, shape (N, D) — unit vectors
        norms : np.ndarray, shape (N,) — original L2 norms
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-10)  # Prevent division by zero
        normalized = embeddings / norms
        return normalized, norms.squeeze()

    # ── Single Inference ─────────────────────────────────────────────────
    def get_embedding(self, face_crop: np.ndarray) -> EmbeddingResult:
        """
        Generate a 512-d face embedding from an aligned 112×112 crop.

        Parameters
        ----------
        face_crop : np.ndarray
            Aligned face crop (112×112×3, BGR, uint8).

        Returns
        -------
        EmbeddingResult
            Contains the L2-normalized 512-d embedding.
        """
        t_total = time.perf_counter()

        # Preprocess → (1, 3, 112, 112)
        blob = self._preprocess_single(face_crop)[np.newaxis, :]

        # Inference
        t_infer = time.perf_counter()
        outputs = self._session.run(self._output_names, {self._input_name: blob})
        infer_ms = (time.perf_counter() - t_infer) * 1000

        # Extract and normalize
        raw_embedding = outputs[0].flatten().astype(np.float32)
        norm_before = float(np.linalg.norm(raw_embedding))

        normalized, _ = self._l2_normalize(raw_embedding[np.newaxis, :])
        embedding = normalized[0]

        total_ms = (time.perf_counter() - t_total) * 1000
        self.stats.record(total_ms, batch_size=1)

        logger.debug(
            "ArcFace embedding: dim=%d, norm_before=%.3f, infer=%.1fms, total=%.1fms",
            len(embedding), norm_before, infer_ms, total_ms,
        )

        return EmbeddingResult(
            embedding=embedding,
            inference_ms=total_ms,
            norm_before=norm_before,
        )

    # ── Batch Inference ──────────────────────────────────────────────────
    def get_embeddings_batch(
        self, crops: List[np.ndarray]
    ) -> List[EmbeddingResult]:
        """
        Generate embeddings for multiple face crops in a single batch.

        Parameters
        ----------
        crops : list of np.ndarray
            List of aligned face crops (112×112×3, BGR, uint8).

        Returns
        -------
        list of EmbeddingResult
        """
        if not crops:
            return []

        t_total = time.perf_counter()

        # Preprocess batch
        batch = self._preprocess_batch(crops)

        # Inference
        t_infer = time.perf_counter()
        outputs = self._session.run(self._output_names, {self._input_name: batch})
        infer_ms = (time.perf_counter() - t_infer) * 1000

        # Extract and normalize all embeddings
        raw_embeddings = outputs[0].astype(np.float32)
        norms_before = np.linalg.norm(raw_embeddings, axis=1)
        normalized, _ = self._l2_normalize(raw_embeddings)

        total_ms = (time.perf_counter() - t_total) * 1000
        self.stats.record(total_ms, batch_size=len(crops))

        per_face_ms = total_ms / len(crops)

        results = []
        for i in range(len(crops)):
            results.append(EmbeddingResult(
                embedding=normalized[i],
                inference_ms=per_face_ms,
                norm_before=float(norms_before[i]),
            ))

        logger.debug(
            "ArcFace batch: %d faces, infer=%.1fms, total=%.1fms (%.1fms/face)",
            len(crops), infer_ms, total_ms, per_face_ms,
        )

        return results

    # ── Properties ───────────────────────────────────────────────────────
    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    @property
    def input_size(self) -> int:
        return self._input_size

    @property
    def model_path(self) -> Path:
        return self._model_path

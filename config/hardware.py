"""
SentryID Hardware Configuration Module
=======================================
Auto-detects platform (Darwin/CoreML, Linux+CUDA/TensorRT)
and returns the correct ONNX Runtime ExecutionProvider list.

Usage:
    from config.hardware import HardwareConfig
    cfg = HardwareConfig()
    print(cfg.providers)       # ['CoreMLExecutionProvider', 'CPUExecutionProvider']
    print(cfg.fps_target)      # 15
    print(cfg.platform_tag)    # 'apple_silicon'
"""

import platform
import subprocess
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

logger = logging.getLogger("sentryid.hardware")


class Platform(Enum):
    APPLE_SILICON = "apple_silicon"
    NVIDIA_GPU = "nvidia_gpu"
    CPU_ONLY = "cpu_only"


# ── FPS targets per platform ────────────────────────────────────────────────
FPS_TARGETS = {
    Platform.APPLE_SILICON: 15,
    Platform.NVIDIA_GPU: 30,
    Platform.CPU_ONLY: 10,
}

# ── Detection thresholds ────────────────────────────────────────────────────
DEFAULT_DETECTION_THRESHOLD = 0.5
DEFAULT_RECOGNITION_THRESHOLD = 0.65
DEFAULT_TRACKING_THRESHOLD = 0.6

# ── Attendance settings ─────────────────────────────────────────────────────
ATTENDANCE_COOLDOWN_SECONDS = 3600       # 1-hour duplicate prevention
PERSISTENCE_FRAME_COUNT = 5              # frames before marking attendance

# ── Model paths (relative to project root) ───────────────────────────────────
MODEL_DIR = "models"
RETINA_FP32 = f"{MODEL_DIR}/det_10g.onnx"
RETINA_FP16 = f"{MODEL_DIR}/det_10g_fp16.onnx"
ARCFACE_FP32 = f"{MODEL_DIR}/w600k_r50.onnx"
ARCFACE_FP16 = f"{MODEL_DIR}/w600k_r50_fp16.onnx"
MANIFEST_PATH = f"{MODEL_DIR}/manifest.json"

# ── Gallery / Attendance paths ───────────────────────────────────────────────
GALLERY_DIR = "data/gallery"
ATTENDANCE_DIR = "data/attendance"


def _detect_nvidia_gpu() -> bool:
    """Check whether an NVIDIA GPU with CUDA support is available."""
    try:
        result = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _detect_cuda_available() -> bool:
    """Try importing the CUDA execution provider from onnxruntime."""
    try:
        import onnxruntime as ort  # noqa: F811
        available = ort.get_available_providers()
        return "CUDAExecutionProvider" in available
    except ImportError:
        return False


def _detect_tensorrt_available() -> bool:
    """Check if TensorRT execution provider is available."""
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        return "TensorRTExecutionProvider" in available
    except ImportError:
        return False


def _detect_coreml_available() -> bool:
    """Check if CoreML execution provider is available."""
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        return "CoreMLExecutionProvider" in available
    except ImportError:
        return False


def detect_platform() -> Platform:
    """
    Determine the best available platform for inference.

    Priority:
      1.  Darwin (macOS) → Apple Silicon / CoreML
      2.  Linux + NVIDIA GPU → TensorRT / CUDA
      3.  Fallback → CPU only
    """
    system = platform.system()
    machine = platform.machine()

    if system == "Darwin" and machine == "arm64":
        logger.info("Detected Apple Silicon (M-series). Using CoreML provider.")
        return Platform.APPLE_SILICON

    if system == "Linux" and (_detect_nvidia_gpu() or _detect_cuda_available()):
        logger.info("Detected Linux with NVIDIA GPU. Using CUDA/TensorRT provider.")
        return Platform.NVIDIA_GPU

    logger.warning(
        "No accelerated hardware detected (system=%s, machine=%s). "
        "Falling back to CPU-only inference.",
        system,
        machine,
    )
    return Platform.CPU_ONLY


@dataclass
class HardwareConfig:
    """
    Immutable hardware configuration resolved at startup.

    Attributes
    ----------
    detected_platform : Platform
        Auto-detected or overridden platform enum.
    providers : List[str]
        Ordered list of ONNX Runtime execution providers.
    fps_target : int
        Target FPS for the inference loop.
    retina_model : str
        Path to the RetinaFace ONNX model.
    arcface_model : str
        Path to the ArcFace ONNX model.
    detection_threshold : float
        Minimum confidence for face detection.
    recognition_threshold : float
        Minimum cosine similarity for identity match.
    tracking_threshold : float
        ByteTrack association threshold.
    attendance_cooldown : int
        Seconds before the same person can be logged again.
    persistence_frames : int
        Number of consecutive frames before attendance is confirmed.
    """

    detected_platform: Platform = field(default_factory=detect_platform)
    providers: List[str] = field(default_factory=list)
    fps_target: int = 0
    retina_model: str = ""
    arcface_model: str = ""
    detection_threshold: float = DEFAULT_DETECTION_THRESHOLD
    recognition_threshold: float = DEFAULT_RECOGNITION_THRESHOLD
    tracking_threshold: float = DEFAULT_TRACKING_THRESHOLD
    attendance_cooldown: int = ATTENDANCE_COOLDOWN_SECONDS
    persistence_frames: int = PERSISTENCE_FRAME_COUNT

    def __post_init__(self) -> None:
        self._resolve_providers()
        self._resolve_fps()
        self._resolve_models()
        logger.info(
            "HardwareConfig initialised: platform=%s | providers=%s | fps_target=%d",
            self.detected_platform.value,
            self.providers,
            self.fps_target,
        )

    # ── Internal resolution helpers ──────────────────────────────────────
    def _resolve_providers(self) -> None:
        """Build the ordered provider list for onnxruntime.InferenceSession."""
        if self.providers:
            return  # allow manual override

        if self.detected_platform == Platform.APPLE_SILICON:
            self.providers = self._apple_providers()
        elif self.detected_platform == Platform.NVIDIA_GPU:
            self.providers = self._nvidia_providers()
        else:
            self.providers = ["CPUExecutionProvider"]

    @staticmethod
    def _apple_providers() -> List[str]:
        providers = []
        if _detect_coreml_available():
            providers.append("CoreMLExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    @staticmethod
    def _nvidia_providers() -> List[str]:
        providers = []
        if _detect_tensorrt_available():
            providers.append("TensorRTExecutionProvider")
        if _detect_cuda_available():
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")
        return providers

    def _resolve_fps(self) -> None:
        if self.fps_target == 0:
            self.fps_target = FPS_TARGETS.get(self.detected_platform, 10)

    def _resolve_models(self) -> None:
        """Select FP16 models where the platform supports them natively."""
        use_fp16 = self.detected_platform in (
            Platform.APPLE_SILICON,
            Platform.NVIDIA_GPU,
        )
        if not self.retina_model:
            self.retina_model = RETINA_FP16 if use_fp16 else RETINA_FP32
        if not self.arcface_model:
            self.arcface_model = ARCFACE_FP16 if use_fp16 else ARCFACE_FP32

    # ── Public helpers ───────────────────────────────────────────────────
    @property
    def platform_tag(self) -> str:
        return self.detected_platform.value

    @property
    def is_accelerated(self) -> bool:
        return self.detected_platform != Platform.CPU_ONLY

    def session_options(self) -> "ort.SessionOptions":
        """Return tuned SessionOptions for the detected platform."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3  # warnings only

        if self.detected_platform == Platform.NVIDIA_GPU:
            opts.intra_op_num_threads = 4
        elif self.detected_platform == Platform.APPLE_SILICON:
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 2
        else:
            opts.intra_op_num_threads = 2

        return opts

    def summary(self) -> dict:
        """Serialisable summary for logging / API telemetry."""
        return {
            "platform": self.detected_platform.value,
            "providers": self.providers,
            "fps_target": self.fps_target,
            "retina_model": self.retina_model,
            "arcface_model": self.arcface_model,
            "detection_threshold": self.detection_threshold,
            "recognition_threshold": self.recognition_threshold,
            "tracking_threshold": self.tracking_threshold,
            "is_accelerated": self.is_accelerated,
        }


# ── Module-level singleton ──────────────────────────────────────────────────
_config: Optional[HardwareConfig] = None


def get_hardware_config(force_platform: Optional[Platform] = None) -> HardwareConfig:
    """
    Return (and lazily create) the global HardwareConfig singleton.

    Parameters
    ----------
    force_platform : Platform, optional
        Override auto-detection for testing or container builds.
    """
    global _config
    if _config is None or force_platform is not None:
        if force_platform:
            _config = HardwareConfig(detected_platform=force_platform)
        else:
            _config = HardwareConfig()
    return _config


# ── CLI quick-check ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    logging.basicConfig(level=logging.INFO, format="%(name)s | %(message)s")
    cfg = get_hardware_config()
    print(json.dumps(cfg.summary(), indent=2))

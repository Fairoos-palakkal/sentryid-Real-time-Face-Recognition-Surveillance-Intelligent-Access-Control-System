#!/usr/bin/env python3
"""
SentryID Model Conversion Pipeline
====================================
Downloads InsightFace buffalo_l weights (RetinaFace det_10g + ArcFace w600k_r50),
converts to FP16 ONNX, optionally builds TensorRT engines, validates CoreML
compatibility, and writes a manifest.json tracking versions and checksums.

Usage:
    python scripts/convert_models.py                  # Auto-detect platform
    python scripts/convert_models.py --platform mac   # Force CoreML path
    python scripts/convert_models.py --platform gpu   # Force TensorRT path
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sentryid.convert")

# ── Constants ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "manifest.json"

BUFFALO_L_URL = (
    "https://github.com/deepinsight/insightface/releases/download/"
    "v0.7/buffalo_l.zip"
)

# Expected model filenames inside the buffalo_l archive
RETINA_FILENAME = "det_10g.onnx"
ARCFACE_FILENAME = "w600k_r50.onnx"

# FP16 output filenames
RETINA_FP16_FILENAME = "det_10g_fp16.onnx"
ARCFACE_FP16_FILENAME = "w600k_r50_fp16.onnx"

# TensorRT output filenames
RETINA_TRT_FILENAME = "det_10g_fp16.engine"
ARCFACE_TRT_FILENAME = "w600k_r50_fp16.engine"

TRT_WORKSPACE_GB = 4


# ── Data Classes ─────────────────────────────────────────────────────────────
@dataclass
class ModelEntry:
    """Metadata for a single model artifact."""
    filename: str
    format: str                     # "onnx_fp32", "onnx_fp16", "tensorrt"
    sha256: str = ""
    size_bytes: int = 0
    created_at: str = ""
    source: str = ""


@dataclass
class Manifest:
    """Tracks all model versions/hashes for reproducibility."""
    version: str = "1.0.0"
    platform: str = ""
    created_at: str = ""
    models: Dict[str, dict] = field(default_factory=dict)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        logger.info("Manifest saved to %s", path)

    @staticmethod
    def load(path: Path) -> "Manifest":
        with open(path) as f:
            data = json.load(f)
        m = Manifest(**{k: v for k, v in data.items() if k != "models"})
        m.models = data.get("models", {})
        return m


# ── Utility Helpers ──────────────────────────────────────────────────────────
def sha256_file(filepath: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_progress(url: str, dest: Path) -> None:
    """Download a file with a console progress bar."""
    logger.info("Downloading %s", url)
    logger.info("Destination: %s", dest)

    dest.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(url, headers={"User-Agent": "SentryID/1.0"})
    response = urllib.request.urlopen(req, timeout=120)

    total = int(response.headers.get("Content-Length", 0))
    downloaded = 0
    block_size = 1024 * 64
    start = time.time()

    with open(dest, "wb") as out:
        while True:
            buf = response.read(block_size)
            if not buf:
                break
            out.write(buf)
            downloaded += len(buf)
            if total > 0:
                pct = downloaded / total * 100
                speed = downloaded / (time.time() - start + 0.001) / 1e6
                sys.stdout.write(
                    f"\r  [{pct:5.1f}%] {downloaded / 1e6:.1f}/{total / 1e6:.1f} MB "
                    f"@ {speed:.1f} MB/s"
                )
                sys.stdout.flush()

    if total > 0:
        sys.stdout.write("\n")
    elapsed = time.time() - start
    logger.info("Download complete in %.1fs (%d bytes)", elapsed, downloaded)


def extract_zip(zip_path: Path, extract_to: Path) -> None:
    """Extract a ZIP archive."""
    logger.info("Extracting %s → %s", zip_path.name, extract_to)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_to)
    logger.info("Extraction complete")


def find_model_in_tree(root: Path, filename: str) -> Optional[Path]:
    """Recursively search for a model file in the extracted tree."""
    for p in root.rglob(filename):
        return p
    return None


# ── Step 1: Download InsightFace buffalo_l ────────────────────────────────────
def download_buffalo_l() -> Path:
    """
    Download the InsightFace buffalo_l model pack if not already cached.
    Returns the path to the extracted directory.
    """
    cache_dir = MODELS_DIR / "_cache"
    zip_path = cache_dir / "buffalo_l.zip"
    extract_dir = cache_dir / "buffalo_l"

    # Check if FP32 models already exist
    retina_fp32 = MODELS_DIR / RETINA_FILENAME
    arcface_fp32 = MODELS_DIR / ARCFACE_FILENAME

    if retina_fp32.exists() and arcface_fp32.exists():
        logger.info("FP32 models already present, skipping download")
        return MODELS_DIR

    # Download if zip not cached
    if not zip_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        download_with_progress(BUFFALO_L_URL, zip_path)
    else:
        logger.info("Using cached archive: %s", zip_path)

    # Extract
    if not extract_dir.exists():
        extract_zip(zip_path, cache_dir)

    # Locate and copy the two models we need
    for filename in [RETINA_FILENAME, ARCFACE_FILENAME]:
        src = find_model_in_tree(cache_dir, filename)
        if src is None:
            raise FileNotFoundError(
                f"Could not find {filename} in downloaded buffalo_l archive. "
                f"Contents: {list(cache_dir.rglob('*.onnx'))}"
            )
        dest = MODELS_DIR / filename
        if not dest.exists():
            shutil.copy2(src, dest)
            logger.info("Copied %s → %s", src.name, dest)

    return MODELS_DIR


# ── Step 2: FP16 ONNX Conversion ─────────────────────────────────────────────
def convert_to_fp16(input_path: Path, output_path: Path) -> Path:
    """
    Convert an ONNX model from FP32 to FP16 using onnxmltools
    and onnxconverter_common.
    """
    if output_path.exists():
        logger.info("FP16 model already exists: %s", output_path.name)
        return output_path

    logger.info("Converting %s → FP16 → %s", input_path.name, output_path.name)

    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError as e:
        logger.error(
            "Missing dependency for FP16 conversion: %s\n"
            "Install with: pip install onnx onnxconverter-common onnxmltools",
            e,
        )
        raise

    model_fp32 = onnx.load(str(input_path))

    # Convert to FP16 — keep certain ops in FP32 for numerical stability
    model_fp16 = float16.convert_float_to_float16(
        model_fp32,
        keep_io_types=True,
        min_positive_val=1e-7,
        max_finite_val=1e4,
    )

    onnx.save(model_fp16, str(output_path))

    original_size = input_path.stat().st_size / 1e6
    fp16_size = output_path.stat().st_size / 1e6
    reduction = (1 - fp16_size / original_size) * 100

    logger.info(
        "FP16 conversion complete: %.1f MB → %.1f MB (%.0f%% reduction)",
        original_size, fp16_size, reduction,
    )
    return output_path


# ── Step 3a: TensorRT Engine Build (GPU path) ────────────────────────────────
def build_tensorrt_engine(onnx_path: Path, engine_path: Path) -> Optional[Path]:
    """
    Build a TensorRT FP16 engine from an ONNX model.
    Requires tensorrt and cuda to be installed.
    """
    if engine_path.exists():
        logger.info("TensorRT engine already exists: %s", engine_path.name)
        return engine_path

    logger.info("Building TensorRT engine: %s → %s", onnx_path.name, engine_path.name)

    try:
        import tensorrt as trt
    except ImportError:
        logger.error(
            "TensorRT not available. Install tensorrt package or use "
            "the GPU Docker image."
        )
        return None

    trt_logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(trt_logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, trt_logger)

    # Parse the ONNX model
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                logger.error("TensorRT parse error: %s", parser.get_error(i))
            raise RuntimeError(f"Failed to parse {onnx_path.name}")

    # Build configuration
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, TRT_WORKSPACE_GB * (1 << 30)
    )
    config.set_flag(trt.BuilderFlag.FP16)

    # Handle dynamic shapes if present
    profile = builder.create_optimization_profile()
    for i in range(network.num_inputs):
        inp = network.get_input(i)
        shape = inp.shape
        # Replace -1 (dynamic) dimensions with reasonable defaults
        min_shape = tuple(1 if s == -1 else s for s in shape)
        opt_shape = tuple(4 if s == -1 else s for s in shape)
        max_shape = tuple(16 if s == -1 else s for s in shape)
        profile.set_shape(inp.name, min_shape, opt_shape, max_shape)
    config.add_optimization_profile(profile)

    logger.info(
        "Building engine with FP16, workspace=%dGB (this may take several minutes)...",
        TRT_WORKSPACE_GB,
    )
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        logger.error("TensorRT engine build failed for %s", onnx_path.name)
        return None

    with open(engine_path, "wb") as f:
        f.write(serialized)

    engine_size = engine_path.stat().st_size / 1e6
    logger.info("TensorRT engine saved: %s (%.1f MB)", engine_path.name, engine_size)
    return engine_path


# ── Step 3b: CoreML Validation (Mac path) ────────────────────────────────────
def validate_coreml_compatibility(fp16_path: Path) -> bool:
    """
    Validate that a FP16 ONNX model loads correctly with CoreMLExecutionProvider.
    """
    logger.info("Validating CoreML compatibility: %s", fp16_path.name)

    try:
        import onnxruntime as ort
    except ImportError:
        logger.error("onnxruntime not installed")
        return False

    available = ort.get_available_providers()
    if "CoreMLExecutionProvider" not in available:
        logger.warning(
            "CoreMLExecutionProvider not available (providers: %s). "
            "Falling back to CPUExecutionProvider for validation.",
            available,
        )
        providers = ["CPUExecutionProvider"]
    else:
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    try:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3

        session = ort.InferenceSession(
            str(fp16_path),
            sess_options=opts,
            providers=providers,
        )

        active_provider = session.get_providers()[0]
        inputs = session.get_inputs()
        outputs = session.get_outputs()

        logger.info(
            "✓ Loaded successfully with provider: %s", active_provider
        )
        logger.info(
            "  Inputs: %s",
            [(inp.name, inp.shape, inp.type) for inp in inputs],
        )
        logger.info(
            "  Outputs: %s",
            [(out.name, out.shape, out.type) for out in outputs],
        )
        return True

    except Exception as e:
        logger.error("✗ CoreML validation failed: %s", e)
        return False


# ── Step 4: Manifest Generation ──────────────────────────────────────────────
def build_manifest(platform_tag: str, model_files: List[Path]) -> Manifest:
    """
    Build a manifest.json tracking all model artifacts.
    """
    manifest = Manifest(
        version="1.0.0",
        platform=platform_tag,
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )

    for model_path in model_files:
        if not model_path.exists():
            continue

        suffix = model_path.suffix
        if suffix == ".engine":
            fmt = "tensorrt"
        elif "fp16" in model_path.stem:
            fmt = "onnx_fp16"
        else:
            fmt = "onnx_fp32"

        entry = ModelEntry(
            filename=model_path.name,
            format=fmt,
            sha256=sha256_file(model_path),
            size_bytes=model_path.stat().st_size,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            source="insightface/buffalo_l" if suffix == ".onnx" else "tensorrt_builder",
        )
        manifest.models[model_path.stem] = asdict(entry)

    return manifest


# ── Orchestrator ─────────────────────────────────────────────────────────────
def run_conversion(platform_override: Optional[str] = None) -> None:
    """
    Full conversion pipeline:
      1. Download buffalo_l weights
      2. Convert to FP16 ONNX
      3. Platform-specific optimization (TensorRT or CoreML validation)
      4. Generate manifest.json
    """
    # Resolve platform
    if platform_override == "gpu":
        plat = "nvidia_gpu"
    elif platform_override == "mac":
        plat = "apple_silicon"
    elif platform.system() == "Darwin" and platform.machine() == "arm64":
        plat = "apple_silicon"
    else:
        plat = "nvidia_gpu"  # Default to GPU for Linux

    logger.info("=" * 60)
    logger.info("SentryID Model Conversion Pipeline")
    logger.info("Platform: %s", plat)
    logger.info("Output:   %s", MODELS_DIR)
    logger.info("=" * 60)

    # ── Step 1: Download ─────────────────────────────────────────────────
    logger.info("\n[1/4] Downloading InsightFace buffalo_l weights...")
    download_buffalo_l()

    retina_fp32 = MODELS_DIR / RETINA_FILENAME
    arcface_fp32 = MODELS_DIR / ARCFACE_FILENAME

    if not retina_fp32.exists() or not arcface_fp32.exists():
        raise FileNotFoundError(
            "FP32 models not found after download. Check network connection."
        )

    # ── Step 2: FP16 Conversion ──────────────────────────────────────────
    logger.info("\n[2/4] Converting to FP16 ONNX...")
    retina_fp16 = convert_to_fp16(retina_fp32, MODELS_DIR / RETINA_FP16_FILENAME)
    arcface_fp16 = convert_to_fp16(arcface_fp32, MODELS_DIR / ARCFACE_FP16_FILENAME)

    all_model_files = [retina_fp32, arcface_fp32, retina_fp16, arcface_fp16]

    # ── Step 3: Platform-specific optimization ───────────────────────────
    if plat == "nvidia_gpu":
        logger.info("\n[3/4] Building TensorRT engines (FP16)...")
        retina_trt = build_tensorrt_engine(
            retina_fp16, MODELS_DIR / RETINA_TRT_FILENAME
        )
        arcface_trt = build_tensorrt_engine(
            arcface_fp16, MODELS_DIR / ARCFACE_TRT_FILENAME
        )
        if retina_trt:
            all_model_files.append(retina_trt)
        if arcface_trt:
            all_model_files.append(arcface_trt)
    elif plat == "apple_silicon":
        logger.info("\n[3/4] Validating CoreML compatibility...")
        retina_ok = validate_coreml_compatibility(retina_fp16)
        arcface_ok = validate_coreml_compatibility(arcface_fp16)

        if not retina_ok:
            logger.warning("RetinaFace FP16 failed CoreML validation — will use CPU")
        if not arcface_ok:
            logger.warning("ArcFace FP16 failed CoreML validation — will use CPU")
    else:
        logger.info("\n[3/4] No platform-specific optimization (CPU mode)")

    # ── Step 4: Manifest ─────────────────────────────────────────────────
    logger.info("\n[4/4] Generating manifest.json...")
    manifest = build_manifest(plat, all_model_files)
    manifest.save(MANIFEST_PATH)

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("CONVERSION COMPLETE")
    logger.info("=" * 60)
    logger.info("Models directory: %s", MODELS_DIR)
    logger.info("Models generated:")
    for name, info in manifest.models.items():
        size_mb = info["size_bytes"] / 1e6
        logger.info("  %-30s  %s  (%.1f MB)", info["filename"], info["format"], size_mb)
    logger.info("Manifest: %s", MANIFEST_PATH)


# ── CLI Entry Point ──────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="SentryID Model Conversion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/convert_models.py                  # Auto-detect
  python scripts/convert_models.py --platform mac   # Force CoreML path
  python scripts/convert_models.py --platform gpu   # Force TensorRT path
  python scripts/convert_models.py --clean           # Remove cache & reconvert
        """,
    )
    parser.add_argument(
        "--platform",
        choices=["mac", "gpu", "cpu"],
        default=None,
        help="Override auto-detected platform (default: auto-detect)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove cached downloads and force re-download",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download step (assumes FP32 models already exist in models/)",
    )

    args = parser.parse_args()

    if args.clean:
        cache_dir = MODELS_DIR / "_cache"
        if cache_dir.exists():
            logger.info("Cleaning cache: %s", cache_dir)
            shutil.rmtree(cache_dir)

    run_conversion(platform_override=args.platform)


if __name__ == "__main__":
    main()

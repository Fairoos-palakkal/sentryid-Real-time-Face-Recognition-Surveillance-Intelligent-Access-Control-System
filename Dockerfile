# ════════════════════════════════════════════════════════════════════════════
# SentryID — Multi-Stage Dockerfile
# ════════════════════════════════════════════════════════════════════════════
# Build:
#   docker build --build-arg PLATFORM=mac -t sentryid:mac .
#   docker build --build-arg PLATFORM=gpu -t sentryid:gpu .
#
# Run:
#   docker-compose --profile mac up
#   docker-compose --profile gpu up
# ════════════════════════════════════════════════════════════════════════════

ARG PLATFORM=mac

# ═══════════════════════════════════════════════════════════════════════════
# Stage 1: Base — Common dependencies shared by all platforms
# ═══════════════════════════════════════════════════════════════════════════
FROM python:3.10-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# System dependencies for OpenCV headless and general build
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1-mesa-glx \
        libsm6 \
        libxext6 \
        libxrender-dev \
        curl \
        git \
    && rm -rf /var/lib/apt/lists/*

# Copy and install base Python deps (everything except onnxruntime)
COPY requirements.txt /tmp/requirements.txt
RUN grep -v "onnxruntime" /tmp/requirements.txt \
    | grep -v "^#" \
    | grep -v "^--extra-index-url" \
    | grep -v "^$" \
    > /tmp/base_requirements.txt \
    && pip install --no-cache-dir -r /tmp/base_requirements.txt \
    && rm -f /tmp/base_requirements.txt /tmp/requirements.txt


# ═══════════════════════════════════════════════════════════════════════════
# Stage 2a: Apple Silicon / CoreML
# ═══════════════════════════════════════════════════════════════════════════
FROM base AS platform-mac

RUN pip install --no-cache-dir \
    onnxruntime-silicon==1.17.0

ENV SENTRYID_PLATFORM=apple_silicon \
    SENTRYID_PROVIDERS="CoreMLExecutionProvider,CPUExecutionProvider" \
    SENTRYID_FPS_TARGET=15


# ═══════════════════════════════════════════════════════════════════════════
# Stage 2b: NVIDIA GPU / CUDA + TensorRT
# ═══════════════════════════════════════════════════════════════════════════
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS gpu-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive

# Install Python 3.10
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 \
        python3.10-venv \
        python3-pip \
        libglib2.0-0 \
        libgl1-mesa-glx \
        libsm6 \
        libxext6 \
        libxrender-dev \
        curl \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /tmp/requirements.txt
RUN grep -v "onnxruntime" /tmp/requirements.txt \
    | grep -v "^#" \
    | grep -v "^--extra-index-url" \
    | grep -v "^$" \
    > /tmp/base_requirements.txt \
    && pip install --no-cache-dir -r /tmp/base_requirements.txt \
    && rm -f /tmp/base_requirements.txt /tmp/requirements.txt

# Install TensorRT 8.6 + onnxruntime-gpu
RUN pip install --no-cache-dir \
    onnxruntime-gpu==1.17.0 \
    tensorrt==8.6.1

FROM gpu-base AS platform-gpu

ENV SENTRYID_PLATFORM=nvidia_gpu \
    SENTRYID_PROVIDERS="TensorRTExecutionProvider,CUDAExecutionProvider,CPUExecutionProvider" \
    SENTRYID_FPS_TARGET=30


# ═══════════════════════════════════════════════════════════════════════════
# Final Stage: Select platform and copy application
# ═══════════════════════════════════════════════════════════════════════════
FROM platform-${PLATFORM} AS final

WORKDIR /app

# Copy application source
COPY config/ ./config/
COPY core/ ./core/
COPY api/ ./api/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

# Model and data dirs are mounted as volumes
RUN mkdir -p /app/models /app/data/gallery /app/data/attendance

# Run model conversion on first start if models are missing
COPY scripts/convert_models.py ./scripts/convert_models.py

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default: start the API server
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

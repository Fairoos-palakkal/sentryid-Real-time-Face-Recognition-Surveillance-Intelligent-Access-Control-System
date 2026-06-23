<p align="center">
  <h1 align="center">🛡️ SentryID</h1>
  <p align="center">
    <b>Real-time Face Recognition Surveillance & Intelligent Access Control System</b>
  </p>
  <p align="center">
    <a href="#-features"><img src="https://img.shields.io/badge/Face%20Detection-RetinaFace-blue?style=for-the-badge" alt="RetinaFace"></a>
    <a href="#-features"><img src="https://img.shields.io/badge/Embedding-ArcFace-purple?style=for-the-badge" alt="ArcFace"></a>
    <a href="#-features"><img src="https://img.shields.io/badge/Tracking-ByteTrack-green?style=for-the-badge" alt="ByteTrack"></a>
    <a href="#-features"><img src="https://img.shields.io/badge/Search-FAISS-orange?style=for-the-badge" alt="FAISS"></a>
    <a href="#-tech-stack"><img src="https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge" alt="FastAPI"></a>
    <a href="#-tech-stack"><img src="https://img.shields.io/badge/Frontend-React-61DAFB?style=for-the-badge" alt="React"></a>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white" alt="Python 3.11+">
    <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
    <img src="https://img.shields.io/badge/docker-supported-2496ED?logo=docker&logoColor=white" alt="Docker">
    <img src="https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20NVIDIA%20GPU-lightgrey" alt="Platform">
  </p>
</p>

---

SentryID is a production-grade, real-time face recognition system designed for CCTV and webcam surveillance streams. It combines **RetinaFace** for face detection, **ArcFace** for deep face embeddings, **ByteTrack** for multi-object tracking, and **FAISS** for blazing-fast identity search — all orchestrated through a **FastAPI** backend with a modern **React** dashboard.

> **Use Cases:** Office access control · Campus surveillance · Attendance automation · Visitor management · Security monitoring

---

## 📑 Table of Contents

- [✨ Features](#-features)
- [🏗️ Architecture](#️-architecture)
- [📁 Project Structure](#-project-structure)
- [🛠️ Tech Stack](#️-tech-stack)
- [⚡ Quick Start](#-quick-start)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Model Setup](#model-setup)
  - [Face Enrollment](#face-enrollment)
  - [Run the Server](#run-the-server)
- [🐳 Docker Deployment](#-docker-deployment)
- [🔌 API Reference](#-api-reference)
- [🖥️ Frontend Dashboard](#️-frontend-dashboard)
- [⚙️ Configuration](#️-configuration)
- [🧪 Testing](#-testing)
- [📊 Performance](#-performance)
- [🗺️ Roadmap](#️-roadmap)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

---

## ✨ Features

| Category | Feature | Details |
|----------|---------|---------|
| 🎯 **Detection** | RetinaFace ONNX | Anchor-based decoding, multi-scale detection, 5-point landmark alignment |
| 🧬 **Recognition** | ArcFace Embeddings | 112×112 → 512-d L2-normalized vectors, batch inference support |
| 📍 **Tracking** | ByteTrack | Two-stage IoU association, low-confidence rescue, lost-buffer recovery |
| 🔎 **Search** | FAISS IndexFlatIP | Sub-millisecond cosine similarity search over the identity gallery |
| 🧠 **State Machine** | Identity Lifecycle | `PENDING → VERIFYING → LOCKED / UNKNOWN` with configurable thresholds |
| 📋 **Attendance** | Auto-logging | Timestamp-based attendance records with deduplication |
| 🌐 **API** | FastAPI + WebSocket | REST endpoints + real-time telemetry & MJPEG video streaming |
| 🖥️ **Dashboard** | React Frontend | Live feed, active tracks, attendance logs, gallery management, system health |
| 🐳 **Deployment** | Docker Multi-stage | Platform-aware builds (macOS / NVIDIA GPU) with Docker Compose profiles |
| ⚙️ **Hardware** | Auto-detection | Automatic CPU/GPU/Apple Silicon detection with optimized provider selection |

---

## 🏗️ Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                        React Frontend                              │
│   Live Feed │ Attendance │ Gallery │ System Health                  │
└──────┬──────────────┬──────────────────────────────────────────────┘
       │ WebSocket    │ REST API
       ▼              ▼
┌────────────────────────────────────────────────────────────────────┐
│                     FastAPI Backend (api/)                          │
│  ┌──────────┐  ┌──────────┐  ┌────────────┐  ┌──────────────┐     │
│  │ main.py  │  │routes.py │  │ws_handler  │  │ annotator.py │     │
│  │ Lifespan │  │CRUD+Health│  │MJPEG+JSON  │  │ HUD Overlay  │     │
│  └────┬─────┘  └──────────┘  └────────────┘  └──────────────┘     │
└───────┼────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│                  Core Vision Pipeline (core/)                      │
│                                                                    │
│  ┌──────────┐   ┌──────────┐   ┌───────────┐   ┌──────────────┐   │
│  │ producer │──▶│ detector │──▶│  tracker  │──▶│  recognizer  │   │
│  │ Frame IO │   │RetinaFace│   │ ByteTrack │   │   ArcFace    │   │
│  └──────────┘   └──────────┘   └───────────┘   └──────┬───────┘   │
│                                                        │           │
│                 ┌──────────────┐   ┌───────────┐       │           │
│                 │state_machine │◀──│  gallery  │◀──────┘           │
│                 │  Identity    │   │   FAISS   │                   │
│                 │  Lifecycle   │   │  Search   │                   │
│                 └──────────────┘   └───────────┘                   │
└────────────────────────────────────────────────────────────────────┘
        │
        ▼
┌────────────────────────────────────────────────────────────────────┐
│              Configuration & Hardware (config/)                     │
│     Auto-detect CPU/GPU/Apple Silicon · ONNX Runtime Providers     │
└────────────────────────────────────────────────────────────────────┘
```

**Pipeline Flow:**
1. **FrameProducer** captures frames from webcam/RTSP/CCTV (threaded, drop-oldest queue)
2. **Detector** runs RetinaFace ONNX with anchor decoding + NMS + 5-point alignment
3. **Tracker** (ByteTrack) assigns persistent IDs across frames via two-stage IoU matching
4. **Recognizer** extracts 512-d ArcFace embeddings for each tracked face
5. **Gallery** performs FAISS cosine similarity search against enrolled identities
6. **StateMachine** manages identity lifecycle: `PENDING → VERIFYING → LOCKED / UNKNOWN`
7. **API** streams annotated video (MJPEG) and telemetry (JSON) over WebSocket

---

## 📁 Project Structure

```
sentryid/
├── api/                          # FastAPI backend
│   ├── __init__.py
│   ├── main.py                   # App factory, lifespan, CORS, MJPEG fallback
│   ├── routes.py                 # REST endpoints: attendance, gallery, health
│   ├── schemas.py                # Pydantic v2 models (StreamPayload, TrackInfo, etc.)
│   ├── ws_handler.py             # WebSocket: ConnectionManager, telemetry + video
│   └── annotator.py              # OpenCV frame annotation: bbox, corners, HUD
│
├── core/                         # Vision pipeline engine
│   ├── __init__.py
│   ├── producer.py               # Threaded frame capture with reconnection
│   ├── detector.py               # RetinaFace ONNX: preprocess → decode → NMS → align
│   ├── tracker.py                # ByteTrack: IoU association, rescue, lost buffer
│   ├── recognizer.py             # ArcFace ONNX: 112×112 → 512-d embeddings
│   ├── gallery.py                # FAISS IndexFlatIP: search, add/remove, persistence
│   ├── state_machine.py          # Identity lifecycle: PENDING → VERIFYING → LOCKED
│   └── pipeline.py               # Full orchestrator: Detect → Track → Recognize → State
│
├── config/                       # Configuration
│   ├── __init__.py
│   └── hardware.py               # Hardware auto-detection, provider selection, FPS targets
│
├── scripts/                      # Utility scripts
│   ├── __init__.py
│   ├── convert_models.py         # Download → FP16 → TensorRT/CoreML → manifest.json
│   └── enroll.py                 # Interactive CLI: webcam → sharpness rank → embed → gallery
│
├── models/                       # ONNX model weights (git-ignored, auto-downloaded)
│   └── .gitkeep
│
├── data/                         # Runtime data
│   ├── gallery/                  # Enrolled face embeddings (FAISS index)
│   └── attendance/               # Attendance log records
│
├── tests/                        # Test suite
│   ├── __init__.py
│   └── test_pipeline.py          # 25 tests: Producer, Detector, Tracker, Pipeline, Perf
│
├── frontend/                     # React dashboard (submodule/separate build)
│
├── Dockerfile                    # Multi-stage: ARG PLATFORM=mac|gpu
├── docker-compose.yml            # Two profiles: mac & gpu with volume mounts
├── requirements.txt              # Pinned Python dependencies
├── .python-version               # Python 3.11+
├── .gitignore                    # Excludes ONNX weights, engines, cache
└── memory.md                     # Development progress tracker
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Detection** | [RetinaFace](https://github.com/deepinsight/insightface) (ONNX) | Multi-scale face detection with landmark alignment |
| **Recognition** | [ArcFace](https://github.com/deepinsight/insightface) (ONNX) | High-accuracy 512-d face embeddings |
| **Tracking** | ByteTrack | Multi-object tracking with IoU-based association |
| **Vector Search** | [FAISS](https://github.com/facebookresearch/faiss) | Sub-millisecond identity lookup |
| **Inference** | [ONNX Runtime](https://onnxruntime.ai/) | Cross-platform inference (CPU / CoreML / CUDA / TensorRT) |
| **Backend** | [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn | Async REST API + WebSocket server |
| **Frontend** | React + Vite | Real-time dashboard with glassmorphic UI |
| **Data Models** | Pydantic v2 | Request/response validation and serialization |
| **Image Processing** | OpenCV + Pillow | Frame capture, preprocessing, and annotation |
| **Math/Science** | NumPy, SciPy | Array operations, linear assignment |
| **Containerization** | Docker + Docker Compose | Multi-platform deployment |

---

## ⚡ Quick Start

### Prerequisites

- **Python** 3.11+
- **Webcam** or RTSP camera stream
- **Git** for cloning the repository
- *(Optional)* **Docker** & **Docker Compose** for containerized deployment
- *(Optional)* **NVIDIA GPU** with CUDA 12+ for GPU-accelerated inference

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/Fairoos-palakkal/sentryid-Real-time-Face-Recognition-Surveillance-Intelligent-Access-Control-System.git
cd sentryid-Real-time-Face-Recognition-Surveillance-Intelligent-Access-Control-System

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

<details>
<summary><b>Platform-Specific Runtime</b></summary>

```bash
# For Apple Silicon (M1/M2/M3) — CoreML acceleration
pip install onnxruntime-silicon==1.17.0

# For NVIDIA GPU — CUDA + TensorRT acceleration
pip install onnxruntime-gpu==1.17.0

# For CPU only (default)
pip install onnxruntime==1.17.0
```
</details>

### Model Setup

Download and convert the required ONNX models:

```bash
python -m scripts.convert_models
```

This will:
1. Download RetinaFace and ArcFace models
2. Convert to FP16 for optimized inference
3. *(If NVIDIA GPU)* Build TensorRT engines
4. *(If Apple Silicon)* Prepare CoreML-compatible models
5. Generate `models/manifest.json` with metadata

### Face Enrollment

Enroll faces into the recognition gallery using the interactive CLI:

```bash
python -m scripts.enroll
```

The enrollment wizard will:
1. Open your webcam for face capture
2. Capture multiple frames and rank by sharpness
3. Extract ArcFace embeddings from the best frames
4. Store the identity in the FAISS gallery index

### Run the Server

```bash
# Start the FastAPI server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

Then open your browser:
- **API Docs:** [http://localhost:8000/docs](http://localhost:8000/docs)
- **Dashboard:** [http://localhost:3000](http://localhost:3000) *(if frontend is running)*

---

## 🐳 Docker Deployment

### Build & Run with Docker Compose

```bash
# macOS / CPU deployment
docker-compose --profile mac up --build

# NVIDIA GPU deployment
docker-compose --profile gpu up --build
```

### Build Manually

```bash
# Build for macOS / Apple Silicon
docker build --build-arg PLATFORM=mac -t sentryid:mac .

# Build for NVIDIA GPU
docker build --build-arg PLATFORM=gpu -t sentryid:gpu .

# Run
docker run -p 8000:8000 --device /dev/video0:/dev/video0 sentryid:mac
```

### Docker Compose Services

| Profile | Runtime | Accelerator |
|---------|---------|-------------|
| `mac` | ONNX Runtime | CoreML (Apple Silicon) / CPU |
| `gpu` | ONNX Runtime GPU | CUDA + TensorRT (NVIDIA) |

Both profiles include:
- Volume mounts for `models/`, `data/gallery/`, and `data/attendance/`
- Automatic model download on first run
- Health check endpoints

---

## 🔌 API Reference

### REST Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | System health: CPU, RAM, model status |
| `GET` | `/api/attendance` | List attendance records |
| `GET` | `/api/gallery` | List enrolled identities |
| `POST` | `/api/gallery` | Enroll a new person |
| `DELETE` | `/api/gallery/{person_id}` | Remove a person from gallery |
| `POST` | `/api/pipeline/restart` | Restart the vision pipeline |
| `GET` | `/api/stream/mjpeg` | MJPEG video stream (fallback) |

### WebSocket

| Endpoint | Channel | Data |
|----------|---------|------|
| `ws://localhost:8000/ws` | `telemetry` | JSON: active tracks, FPS, identity states |
| `ws://localhost:8000/ws` | `video` | MJPEG frames (binary) |

### Schemas (Pydantic v2)

- **`StreamPayload`** — Real-time telemetry frame data
- **`TrackInfo`** — Individual track: bbox, identity, confidence, state
- **`AttendanceRecord`** — Logged attendance entry with timestamps
- **`GalleryEntry`** — Enrolled identity metadata
- **`HealthResponse`** — System resource usage and model status

---

## 🖥️ Frontend Dashboard

The React frontend provides a modern, glassmorphic surveillance dashboard with four main pages:

| Page | Description | Key Features |
|------|-------------|--------------|
| **🎥 Live Feed** | Real-time video with active track overlay | MJPEG stream, AnimatePresence transitions, confidence bars |
| **📋 Attendance** | Auto-polling attendance log table | Shadcn-style components, real-time updates |
| **👤 Gallery** | Enrolled identity management | Glassmorphic cards, confirm-delete dialogs, enrollment prompts |
| **⚙️ System** | Health monitoring and control | CPU/RAM progress bars, model status grid, pipeline restart |

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The dashboard connects to the backend via WebSocket for real-time telemetry and video streaming.

---

## ⚙️ Configuration

### Hardware Auto-Detection (`config/hardware.py`)

SentryID automatically detects your hardware and selects the optimal ONNX Runtime execution provider:

| Platform | Provider | Notes |
|----------|----------|-------|
| Apple Silicon (M1/M2/M3) | `CoreMLExecutionProvider` | Requires `onnxruntime-silicon` |
| NVIDIA GPU | `CUDAExecutionProvider` / `TensorrtExecutionProvider` | Requires `onnxruntime-gpu` |
| CPU (fallback) | `CPUExecutionProvider` | Works everywhere |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SENTRYID_CAMERA` | `0` | Camera index or RTSP URL |
| `SENTRYID_HOST` | `0.0.0.0` | API server host |
| `SENTRYID_PORT` | `8000` | API server port |
| `SENTRYID_MODEL_DIR` | `./models` | Path to ONNX model directory |
| `SENTRYID_GALLERY_DIR` | `./data/gallery` | Path to FAISS gallery storage |
| `SENTRYID_ATTENDANCE_DIR` | `./data/attendance` | Path to attendance log storage |

---

## 🧪 Testing

The project includes a comprehensive test suite with **25 tests** covering all pipeline stages:

```bash
# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ --cov=core --cov-report=html
```

### Test Coverage

| Module | Tests | Coverage |
|--------|-------|----------|
| `FrameProducer` | Queue behavior, reconnection, drop-oldest | ✅ |
| `Detector` | Preprocessing, anchor decoding, NMS | ✅ |
| `Tracker` | IoU matching, rescue, lost buffer, ID persistence | ✅ |
| `Recognizer` | Embedding extraction, L2 normalization, batch mode | ✅ |
| `Gallery` | FAISS search, add/remove, persistence | ✅ |
| `Pipeline` | End-to-end integration | ✅ |
| **Performance** | FPS benchmarks, latency targets | ✅ |

---

## 📊 Performance

| Metric | Apple M2 (CoreML) | NVIDIA RTX 3080 (TensorRT) | CPU (i7-12700) |
|--------|-------------------|---------------------------|----------------|
| Detection (RetinaFace) | ~15ms | ~5ms | ~45ms |
| Embedding (ArcFace) | ~8ms | ~3ms | ~25ms |
| FAISS Search (1000 faces) | <1ms | <1ms | <1ms |
| Full Pipeline FPS | ~25 FPS | ~45 FPS | ~12 FPS |

> **Note:** Performance varies based on input resolution, number of faces, and hardware configuration.

---

## 🗺️ Roadmap

- [x] **Phase 1** — Project Foundation: Hardware config, model conversion, Docker
- [x] **Phase 2** — Vision Pipeline: Frame producer, detector, tracker
- [x] **Phase 3** — Recognition Brain: Embeddings, FAISS gallery, state machine
- [x] **Phase 4** — API Backend: FastAPI REST + WebSocket + MJPEG
- [x] **Phase 4** — React Frontend: Dashboard with live feed, attendance, gallery, system
- [ ] **Phase 5** — Multi-camera support with stream multiplexing
- [ ] **Phase 6** — Alert system (email, webhook, push notifications)
- [ ] **Phase 7** — Face anti-spoofing (liveness detection)
- [ ] **Phase 8** — Edge deployment (Jetson Nano, Raspberry Pi)

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. **Fork** the repository
2. **Create** your feature branch (`git checkout -b feature/amazing-feature`)
3. **Commit** your changes (`git commit -m 'Add amazing feature'`)
4. **Push** to the branch (`git push origin feature/amazing-feature`)
5. **Open** a Pull Request

### Development Guidelines

- Follow PEP 8 for Python code style
- Add tests for new pipeline components
- Update `memory.md` after significant changes
- Use type hints throughout the codebase
- Keep ONNX model files out of version control

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

<p align="center">
  <b>Built with ❤️ by <a href="https://github.com/Fairoos-palakkal">Fairoos Palakkal</a></b>
  <br>
  <sub>If you found this project useful, please consider giving it a ⭐</sub>
</p>

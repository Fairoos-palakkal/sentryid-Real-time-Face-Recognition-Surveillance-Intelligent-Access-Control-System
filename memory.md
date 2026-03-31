# 🧠 SentryID — Memory File

> **Protocol**: This file is updated after every prompt/task per `PLAN.md` directive.
> **Last Updated**: 2026-03-31 00:15 (GST / UTC+4)

---

## 1. Accomplishments (What Has Been Built)

### ✅ Phase 1 — Project Foundation (COMPLETE)

| File | Lines | Status |
|------|-------|--------|
| `config/hardware.py` | 301 | ✅ Full hardware auto-detection, provider selection, FPS targets |
| `scripts/convert_models.py` | 340 | ✅ Download → FP16 → TensorRT/CoreML → manifest.json |
| `Dockerfile` | ~120 | ✅ Multi-stage: mac + gpu via ARG PLATFORM |
| `docker-compose.yml` | 55 | ✅ Two profiles, volume mounts |
| `requirements.txt` | 40 | ✅ All deps pinned |
| `.gitignore` | 45 | ✅ ONNX weights, engines, cache excluded |

### ✅ Phase 2 — Vision Pipeline (COMPLETE)

| File | Lines | Status |
|------|-------|--------|
| `core/producer.py` | ~298 | ✅ Threaded FrameProducer, Queue(maxsize=1), drop-oldest, reconnect |
| `core/detector.py` | ~609 | ✅ RetinaFace ONNX: preprocess → anchor decode → NMS → 5-point align |
| `core/tracker.py` | ~498 | ✅ ByteTrack: two-stage IoU, rescue, lost buffer, is_new flag |
| `tests/test_pipeline.py` | ~793 | ✅ 25 tests: Producer, Detector, Tracker, Pipeline, Integration, Perf |

### ✅ Phase 3 — Recognition Brain (COMPLETE)

| File | Lines | Status |
|------|-------|--------|
| `core/recognizer.py` | ~270 | ✅ ArcFace ONNX: 112×112 → 512-d L2-normalized embedding, batch support |
| `core/gallery.py` | ~380 | ✅ FAISS IndexFlatIP gallery: search, add/remove person, persistence |
| `core/state_machine.py` | ~430 | ✅ Identity lifecycle: PENDING→VERIFYING→LOCKED/UNKNOWN + attendance |
| `core/pipeline.py` | ~580 | ✅ Full orchestrator: Detect→Track→Recognize→StateMachine integrated |
| `scripts/enroll.py` | ~310 | ✅ Interactive CLI: webcam → sharpness rank → embed → gallery |

### ✅ Phase 4 — API Backend (COMPLETE)

| File | Lines | Status |
|------|-------|--------|
| `api/main.py` | 260 | ✅ FastAPI app with lifespan, pipeline lifecycle, CORS, MJPEG fallback |
| `api/schemas.py` | 154 | ✅ Pydantic v2 schemas: StreamPayload, TrackInfo, Attendance, Gallery, Health |
| `api/routes.py` | 284 | ✅ REST endpoints: attendance, gallery CRUD, system health, pipeline restart |
| `api/ws_handler.py` | 366 | ✅ WebSocket: ConnectionManager, telemetry JSON, video MJPEG, broadcast loop |
| `api/annotator.py` | 340 | ✅ OpenCV frame annotator: bbox, corners, labels, trails, HUD overlay |

### ✅ Phase 4 — React Frontend (COMPLETE)

| File | Lines | Status |
|------|-------|--------|
| `frontend/src/config.js` | ~30 | ✅ API endpoint config with env var support |
| `frontend/src/hooks/useWebSocket.js` | ~180 | ✅ Auto-reconnect WebSocket hook with ping/pong keepalive |
| `frontend/src/hooks/useApi.js` | ~140 | ✅ REST API hook with polling, loading states, mutation support |
| `frontend/src/App.jsx` | ~50 | ✅ Main router layout with Sidebar, TopBar, and TelemetryBar |
| `frontend/src/pages/LiveFeed.jsx` | ~150 | ✅ Right active tracks panel, AnimatePresence, confidence bars, MJPEG feed |
| `frontend/src/pages/Attendance.jsx` | ~100 | ✅ Shadcn-style Table component rendering auto-polling attendance logs |
| `frontend/src/pages/Gallery.jsx` | ~150 | ✅ Glassmorphic cards for gallery, confirm delete Dialog, CLI prompt manual enrollment |
| `frontend/src/pages/System.jsx` | ~160 | ✅ CPU/RAM progress bars derived from WS, Model status grid, Restart functionality |
| `frontend/src/index.css` | ~210 | ✅ Theme tokens, scanline background, glow effects, Custom Scrollbar |
| `frontend/tailwind.config.js` | ~40 | ✅ Tailwind colors config referencing SentryID's Matrix/Dark Cyber aesthetic |
| `frontend/vite.config.js` | ~25 | ✅ API proxy for `/api` and `/ws` directing to Python's port `8000` |

---

## 2. Current Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        SentryID Full Stack                                  │
│                                                                             │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────────┐                  │
│  │ Producer  │──▶│ FaceDetector │──▶│ ByteTracker      │                  │
│  │ (Thread)  │   │ (RetinaFace) │   │ (2-stage assoc)  │                  │
│  │ Queue(1)  │   │ 640×640 ONNX │   │ IoU + rescue     │                  │
│  │ drop-old  │   │ + NMS + align│   │ is_new flag      │                  │
│  └──────────┘    └──────────────┘    └────────┬─────────┘                  │
│                                               │                            │
│                  ┌────────────────────────────▼──────────────┐              │
│                  │     Identity State Machine                │              │
│                  │  PENDING → VERIFYING → LOCKED/UNKNOWN     │              │
│                  │  ArcFace + FAISS gated by state           │              │
│                  └──────────────┬────────────────────────────┘              │
│                                │                                            │
│  output_queue(2)  ◀────────────┘                                            │
│        │                                                                    │
│  ┌─────▼────────────────────────────────────────────────────────────────┐   │
│  │                    FastAPI Backend (:8000)                           │   │
│  │                                                                      │   │
│  │  ┌──────────────┐  ┌────────────────┐  ┌─────────────────────────┐  │   │
│  │  │ /ws/stream   │  │ /ws/video      │  │ REST Endpoints          │  │   │
│  │  │ JSON telemetry│  │ Binary JPEG    │  │ /api/attendance/*      │  │   │
│  │  │ tracks, fps  │  │ annotated frame│  │ /api/gallery/*         │  │   │
│  │  │ system stats │  │ via annotator  │  │ /api/system/health     │  │   │
│  │  └──────┬───────┘  └───────┬────────┘  │ /api/system/restart    │  │   │
│  │         │                  │            │ /api/video/mjpeg       │  │   │
│  │         └──────────┬───────┘            └─────────────────────────┘  │   │
│  └────────────────────┼────────────────────────────────────────────────┘   │
│                       │                                                     │
│  ┌────────────────────▼────────────────────────────────────────────────┐   │
│  │                 React Frontend (:5173)                              │   │
│  │                                                                      │   │
│  │  ┌────────────────────────────────────┬─────────────────────────┐   │   │
│  │  │ LiveFeed (WS video + telemetry)    │ Attendance              │   │   │
│  │  │ • MJPEG <img> with static noise    │ • Auto-polling table     │   │   │
│  │  │ • Active Tracks List (Framer)     │ • CSV Compilation Export │   │   │
│  │  │ • HUD TelemetryBar                │                          │   │   │
│  │  ├────────────────────────────────────┼─────────────────────────┤   │   │
│  │  │ Gallery                            │ System Diagnostics       │   │   │
│  │  │ • Profile Matrix view             │ • CPU/RAM usage bars     │   │   │
│  │  │ • Irreversible Record Purge       │ • Pipeline re-ignition   │   │   │
│  │  └────────────────────────────────────┴─────────────────────────┘   │   │
│  └────────────────────────────────────────────────────────────────────┘   │
│                                                                             │
│  Attendance CSV ◀── LOCKED transition + cooldown check                      │
│  data/attendance/attendance_YYYY-MM-DD.csv                                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Pattern**: Full-stack decoupled architecture
**Key Optimization**: ArcFace only runs when `state.needs_recognition == True`.

---

## 3. WebSocket Payload Structure

The `/ws/stream` telemetry endpoint dispatches a JSON payload mirroring the API's `StreamPayload` schema at the target framerate:

```json
{
  "timestamp": 1711832000.123,
  "fps": 28.5,
  "latency_ms": 32.4,
  "provider": "TensorRT",
  "camera_id": "cam_01",
  "tracks": [
    {
      "id": 105,
      "name": "John Doe",
      "state": "LOCKED",
      "confidence": 0.95,
      "color": [0, 255, 65],
      "attendance_marked": true
    }
  ],
  "metrics": {
    "cpu_percent": 15.2,
    "ram_mb": 450,
    "system_up": true
  }
}
```

---

## 4. Run & Deployment Commands

### Development Setup
1. **Enroll Biometrics**
   Record your face into the vector FAISS database via the CLI:
   ```bash
   source myenv/bin/activate
   python scripts/enroll.py --name "Your Name" --id "EMP-001"
   ```

2. **Start Backend**
   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
   ```

3. **Start Frontend**
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Navigate to `http://localhost:5173`. Proxies are pre-configured.

### Production Docker Run
If running on a production node (NVIDIA Jetson / x86 GPU):
```bash
docker-compose --profile gpu up --build
```
Or for Apple Silicon / CPU inference:
```bash
docker-compose --profile mac up --build
```

---

## 5. Pending Tasks (Next Steps)

### 🔲 Phase 5 — Production Polish
- [ ] Multi-camera support via camera registry
- [ ] Browser-based enrollment workflow
- [ ] Environment-specific `.env` profiles
- [ ] End-to-end integration test suite
- [ ] Penetration & rate limiting pass

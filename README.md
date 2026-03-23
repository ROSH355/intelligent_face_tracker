# Intelligent Face Tracker with Auto-Registration and Unique Visitor Counting

A production-grade AI system that detects, tracks, and identifies faces in real-time
using YOLOv8, ArcFace embeddings, and ByteTrack — logging every entry/exit event
to PostgreSQL with accurate unique visitor counting.

> This project is a part of a hackathon run by https://katomaran.com

---

## Features

- Real-time face detection using YOLOv8 (face-specific model)
- Face recognition via InsightFace ArcFace embeddings (512-dim vectors)
- Persistent identity tracking with ByteTrack across frames
- Auto-registration of new faces with unique IDs (PERSON_001, PERSON_002...)
- Re-identification of returning visitors without inflating count
- ENTRY and EXIT event detection with configurable timeout
- Triple logging — PostgreSQL database, events.log file, console
- Live HUD overlay showing unique visitor count and FPS
- Performance monitoring with per-stage latency breakdown
- Supports both local video files and RTSP camera streams
- Fully modular Python architecture with JSON config

---

## Tech Stack

| Component       | Technology              |
|-----------------|-------------------------|
| Face Detection  | YOLOv8n-face (Ultralytics) |
| Face Embedding  | InsightFace ArcFace (buffalo_sc) |
| Face Tracking   | ByteTrack (via Supervision) |
| Backend         | Python 3.10             |
| Database ORM    | SQLAlchemy + PostgreSQL  |
| Video I/O       | OpenCV                  |
| Config          | JSON                    |
| Logging         | Python logging (Rotating File) |

---

## Project Structure
```
face_tracker/
├── main.py                  # Entry point
├── config.json              # All tunable parameters
├── requirements.txt         # Dependencies
├── src/
│   ├── config_loader.py     # JSON config reader
│   ├── video_reader.py      # Video/RTSP input handler
│   ├── detector.py          # YOLOv8 face detector
│   ├── face_preprocessor.py # Crop + resize for ArcFace
│   ├── embedder.py          # ArcFace embedding generator
│   ├── matcher.py           # Face registration + matching
│   ├── tracker.py           # ByteTrack wrapper
│   ├── event_handler.py     # Entry/Exit event logic
│   ├── visitor_counter.py   # Unique visitor counting
│   ├── performance.py       # FPS + latency monitoring
│   ├── logger.py            # Logging setup
│   └── database/
│       ├── db.py            # DB connection manager
│       └── models.py        # SQLAlchemy ORM models
├── data/
│   ├── crops/               # Saved face crop images
│   └── logs/                # events.log lives here
├── models/                  # YOLO weights
├── registered_faces/        # Saved embeddings (.npy)
└── docs/
    └── architecture.md      # System architecture details
```

---

## Setup Instructions

### 1. Prerequisites
- Python 3.10
- PostgreSQL installed and running
- Git

### 2. Clone the Repository
```bash
git clone https://github.com/yourusername/face_tracker.git
cd face_tracker
```

### 3. Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\Activate.ps1       # Windows PowerShell
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Install InsightFace (Windows — pre-built wheel)
```bash
pip install https://github.com/Gourieff/Assets/raw/main/Insightface/insightface-0.7.3-cp310-cp310-win_amd64.whl
pip uninstall numpy -y
pip install "numpy>=1.23,<2.0"
pip uninstall opencv-python opencv-python-headless -y
pip install opencv-python==4.9.0.80
```

### 6. Download YOLO Face Weights
```bash
python -c "from ultralytics import YOLO; YOLO('yolov8n-face.pt')"
move yolov8n-face.pt models\yolov8n-face.pt
```

### 7. Setup PostgreSQL
```bash
psql -U postgres -c "CREATE DATABASE face_tracker_db;"
```

### 8. Configure `config.json`
```json
{
  "video": {
    "source": "data/test_video.mp4",
    "is_rtsp": false,
    "frame_skip": 0,
    "resize_width": 1280,
    "resize_height": 720
  },
  "database": {
    "host": "localhost",
    "port": 5432,
    "name": "face_tracker_db",
    "user": "postgres",
    "password": "YOUR_PASSWORD_HERE"
  }
}
```

### 9. Add Test Video
Place any `.mp4` file at `data/test_video.mp4`
Or set an RTSP URL in `config.json` with `"is_rtsp": true`

### 10. Run
```bash
python main.py
```

---

## Configuration Reference

| Key | Default | Description |
|-----|---------|-------------|
| `video.source` | `data/test_video.mp4` | Video file path or RTSP URL |
| `video.is_rtsp` | `false` | Set `true` for live camera stream |
| `video.frame_skip` | `0` | Skip N frames between processing (0=none) |
| `video.resize_width` | `1280` | Frame resize width |
| `video.resize_height` | `720` | Frame resize height |
| `detection.confidence_threshold` | `0.4` | Min YOLO confidence to accept detection |
| `embedding.similarity_threshold` | `0.45` | Min cosine similarity to match identity |
| `tracking.exit_timeout_seconds` | `5` | Seconds before absent face triggers EXIT |

---

## Pipeline Architecture
```
Video Source (MP4 / RTSP)
        │
        ▼
  [ VideoReader ]
  Frame extraction + resize
        │
        ▼
  [ FaceDetector ]
  YOLOv8n-face → bounding boxes
        │
        ▼
  [ FaceTracker ]
  ByteTrack → stable track IDs
        │
        ▼
  [ FacePreprocessor ]
  Crop + pad + resize to 112×112 RGB
        │
        ▼
  [ FaceEmbedder ]
  ArcFace ONNX → 512-dim embedding
        │
        ▼
  [ FaceMatcher ]
  Cosine similarity → person_uid
  New face? → Register + save .npy
        │
        ▼
  [ EventHandler ]
  ENTRY on first appearance
  EXIT after timeout
        │
        ├──────────────────────┐
        ▼                      ▼
  [ PostgreSQL DB ]      [ events.log ]
  persons table          Structured log
  face_events table      file (rotating)
  visitor_log table
        │
        ▼
  [ VisitorCounter ]
  Unique person_uid set
  No double counting
        │
        ▼
  [ HUD Overlay ]
  Live stats on video window
```

---

## Sample Output

### Terminal
```
[FaceMatcher] NEW PERSON → PERSON_001 (confidence=0.89)
[EventHandler] ENTRY → PERSON_001 [Track 1] Frame 1
[EventHandler] EXIT  → PERSON_001 [Track 1] Frame 45 (after 5s)
[Frame 30] FPS: 2.1 | Unique: 8 | Active: 5 | Frame: 487ms
```

### events.log
```
2026-03-22 13:00:01 | INFO | ENTRY | person=PERSON_001 | track=1 | frame=1 | conf=0.89
2026-03-22 13:00:06 | INFO | EXIT  | person=PERSON_001 | track=1 | frame=45 | after=5s
```

### Database
```sql
SELECT person_uid, first_seen, visit_count FROM persons;
 person_uid |         first_seen         | visit_count
------------+----------------------------+-------------
 PERSON_001 | 2026-03-22 07:25:28.081746 |           2
 PERSON_002 | 2026-03-22 07:25:28.102006 |           1
```

### Performance Report
```
=====================================================
         PERFORMANCE REPORT
=====================================================
  Total Frames Processed : 240
  Avg FPS                : 2.1
  Avg Frame Time         : 487.3 ms
-----------------------------------------------------
  Per-Stage Breakdown:
    detection    :   210.4 ms
    embedding    :   180.2 ms
    db_write     :    22.4 ms
    tracking     :     2.1 ms
    matching     :     0.8 ms
=====================================================
```
## Live Dashboard

Run the Streamlit dashboard alongside the tracker:
```bash
streamlit run dashboard.py
```

Open http://localhost:8501 in your browser.

Dashboard shows:
- Live unique visitor count
- Registered persons with timestamps  
- Color-coded ENTRY/EXIT event feed
- Face crop image gallery
- Session history


---

Video explanation: [Watch Project Demo](https://drive.google.com/drive/folders/1_ZhmUKUxDExfbuH9MhowBaN76_--ErYg?usp=sharing)

## Compute Load Estimation

| Hardware | Approx FPS | Suitable For |
|----------|-----------|--------------|
| CPU only (i5/i7) | 2–4 FPS | Development, testing |
| CPU + optimized (frame skip 2) | 6–8 FPS | Light production |
| GPU (RTX 3060+) | 25–30 FPS | Full real-time |
| Jetson Nano | 8–12 FPS | Edge deployment |

**Bottlenecks (CPU):**
- YOLOv8 detection: ~200ms/frame
- ArcFace embedding: ~180ms/face
- PostgreSQL write: ~20ms/event

---

## Known Limitations

- Similarity threshold tuning needed per environment (lighting, camera angle)
- CPU inference is slower than real-time — GPU recommended for production
- Small faces (under 20px) are skipped — requires minimum camera resolution
- ByteTrack may assign new track IDs on prolonged occlusion

---

## License
MIT License

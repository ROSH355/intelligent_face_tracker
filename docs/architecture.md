# System Architecture

## Component Responsibilities

### VideoReader
- Abstracts video source (file vs RTSP)
- Handles RTSP reconnection and buffer flushing
- Applies frame skipping and resizing

### FaceDetector
- YOLOv8n-face single-pass detection
- Returns bounding boxes + confidence scores
- Configurable confidence and IOU thresholds

### FaceTracker (ByteTrack)
- Assigns stable track IDs across frames
- Handles occlusion with configurable buffer
- Decouples detection noise from identity

### FacePreprocessor
- Pads and clamps bounding boxes
- Resizes crops to ArcFace standard (112x112)
- Filters out faces too small for reliable embedding

### FaceEmbedder (ArcFace)
- Direct ONNX inference on w600k_mbf model
- Produces L2-normalized 512-dim vectors
- Normalization to [-1,1] before inference

### FaceMatcher
- Cosine similarity against in-memory registry
- Loads embeddings from disk on startup (survives restarts)
- Registers new persons with sequential UIDs

### EventHandler
- ENTRY fired on first track appearance
- EXIT fired after configurable timeout
- Saves crop image + DB record per event

### VisitorCounter
- Set-based deduplication by person_uid
- Re-entry of same person does not increment count
- Persists session summary to visitor_log table

### PerformanceMonitor
- Rolling FPS over last 30 frames
- Per-stage latency tracking
- Adaptive skip signal when behind target FPS

## Database Schema

### persons
| Column | Type | Description |
|--------|------|-------------|
| id | Integer PK | Auto increment |
| person_uid | String | PERSON_001 format |
| first_seen | DateTime | First detection time |
| last_seen | DateTime | Most recent detection |
| visit_count | Integer | Total visit count |
| embedding_path | String | Path to .npy file |
| crop_image_path | String | Path to face image |

### face_events
| Column | Type | Description |
|--------|------|-------------|
| id | Integer PK | Auto increment |
| person_uid | FK | Links to persons |
| event_type | String | ENTRY or EXIT |
| timestamp | DateTime | Event time |
| frame_number | Integer | Frame index |
| confidence | Float | Detection score |
| crop_image_path | String | Event face image |
| bbox_x1/y1/x2/y2 | Integer | Bounding box |

### visitor_log
| Column | Type | Description |
|--------|------|-------------|
| id | Integer PK | Auto increment |
| date | DateTime | Session date |
| unique_visitor_count | Integer | Unique persons seen |
| total_events | Integer | Total entry/exit events |
| notes | Text | Session metadata |

## Identity Persistence Flow

1. System starts → loads all `.npy` files from `registered_faces/`
2. Face detected → embedding generated
3. Compared against all loaded embeddings (cosine similarity)
4. Score ≥ threshold → existing person, return UID
5. Score < threshold → new person, assign next UID
6. New UID → save `.npy` + `.jpg` + DB record
7. System restarts → step 1 reloads all embeddings
8. Previously seen persons recognized immediately
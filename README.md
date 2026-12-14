# Real-Time Computer Vision Queue Management System

A real-time queue monitoring prototype built with **YOLOv8, OpenCV, FastAPI, and centroid tracking**. It detects people in a video stream, tracks detections across frames, checks whether each person is inside a configurable queue region (ROI), and exposes queue status through a lightweight web dashboard.

> **Project status:** This repository documents a local prototype. Detection quality and estimated waiting time depend on the camera angle, video quality, ROI calibration, model choice, and the configured minutes-per-person assumption. Validate it with representative footage before using it in an operational setting.

## Features

- **Person detection:** YOLOv8 detects people in each processed frame.
- **Centroid tracking:** assigns stable IDs to detections and tolerates short detection gaps.
- **ROI-based queue counting:** uses a configurable polygon to count people in the queue area.
- **Count smoothing:** applies a rolling average to reduce frame-to-frame count jitter.
- **Wait-time estimate:** estimates waiting time using a configurable minutes-per-person multiplier.
- **FastAPI endpoints:** exposes queue status and an annotated MJPEG video feed.
- **Browser dashboard:** displays the latest queue metrics.

## Architecture

```text
Video source (MP4 or webcam)
          |
          v
    OpenCV frame capture
          |
          v
       YOLOv8
     person detection
          |
          v
   Centroid tracker
   stable person IDs
          |
          v
  ROI membership check
          |
          v
  Count smoothing + wait estimate
          |
          v
       FastAPI
       /      \
      v        v
Dashboard   JSON status + MJPEG feed
```

### Project structure

```text
queue_system/
├── requirements.txt
├── tracker.py       # CentroidTracker: maintains person IDs across frames
├── vision.py        # YOLO inference, ROI logic and smoothing
├── main.py          # FastAPI app and video/API endpoints
├── static/
│   └── index.html   # Browser dashboard
└── demo_queue.mp4   # Optional local test video (not included)
```

## How the system works

1. OpenCV reads frames from the configured video source.
2. YOLOv8 detects people in each frame.
3. The centroid tracker associates new detections with existing tracked people.
4. The bottom-center point of each person's bounding box is tested against the queue ROI polygon. This approximates the person's position on the floor plane better than the box center.
5. A rolling average smooths the raw queue count.
6. FastAPI serves the latest metrics and annotated video independently of the inference loop.

A background vision thread keeps inference separate from dashboard polling. This prevents every API request from triggering a new model inference.

## Requirements

- Python 3.9+
- A webcam or an MP4 video containing people
- CPU or compatible GPU supported by the installed PyTorch/Ultralytics build

Main dependencies:

- `ultralytics` — YOLOv8 inference
- `opencv-python` — video capture and image processing
- `fastapi` and `uvicorn[standard]` — API server
- `numpy` — centroid and distance calculations
- `python-multipart` — multipart support used by the application

The first run may download the configured YOLO model weights automatically through Ultralytics.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Chenthurr/Queue_Analysis_System.git
cd Queue_Analysis_System
```

### 2. Create an environment and install dependencies

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure the video source

Place an MP4 file in the project root and name it `demo_queue.mp4`, or update `VIDEO_SOURCE` in `main.py` to point to your own video.

For a local webcam, configure:

```python
VIDEO_SOURCE = 0
```

The demo video is intentionally not committed; use footage you have permission to process.

### 4. Calibrate the queue region

Update `ROI_POLYGON` in `main.py` to match the queue area in your video:

1. Start the application.
2. Open `http://127.0.0.1:8000/api/video-feed`.
3. Inspect the annotated frame and note the video resolution.
4. Edit the polygon's `(x, y)` coordinates to trace the queue floor area.
5. Restart the application and verify that people outside the queue are excluded.

The current polygon is a placeholder and must be calibrated for each camera view.

### 5. Start the application

```bash
python main.py
```

Open the dashboard at **http://127.0.0.1:8000**.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Queue dashboard |
| GET | `/api/queue-status` | Latest queue metrics as JSON |
| GET | `/api/video-feed` | Annotated MJPEG video stream |

The status response includes fields such as `queue_count`, `raw_count`, `estimated_wait_minutes`, `tracked_people`, and `timestamp`.

## Configuration and tuning

The following values are passed to `QueueVision(...)` in `main.py`:

| Parameter | Purpose | Trade-off |
|---|---|---|
| `minutes_per_person` | Converts queue count into an estimated wait | Must be calibrated using observed service times |
| `smoothing_window` | Number of recent counts used for smoothing | Larger windows reduce jitter but react more slowly |
| `max_disappeared` | Frames a track can remain missing | Larger values tolerate occlusion but may retain people who have left |
| `model_path` | YOLO model weights | Larger models may improve detection but require more compute |

## Limitations and responsible use

- The ROI is camera-specific and must be calibrated for every deployment.
- Occlusion, crowd density, lighting, camera movement, and viewing angle can affect detection and tracking.
- The wait-time value is an estimate based on a configurable multiplier, not a learned service-time prediction.
- The prototype has not been presented here as a production-validated system.
- Use video only when you have the right to process it, and consider privacy, signage, retention, and applicable local requirements before deployment.

## Suggested validation

Before relying on the output, test representative clips and compare the system's queue count with manually labelled counts. Record count error, missed detections, false positives, and wait-time estimation error across different lighting and crowd conditions.

## Future improvements

- [ ] Add a configurable ROI editor instead of editing pixel coordinates in code.
- [ ] Add automated tests for tracking, ROI membership, and count smoothing.
- [ ] Add structured logs and health/readiness checks.
- [ ] Add queue-count history and exportable analytics.
- [ ] Evaluate detection and counting accuracy on labelled test videos.
- [ ] Add Docker-based setup and deployment documentation.

## License

See the repository's license file, if present, for usage terms.

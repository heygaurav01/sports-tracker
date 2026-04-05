# Multi-Object Detection and Persistent ID Tracking

A complete computer vision pipeline for detecting and tracking multiple players in sports videos. The system assigns unique IDs and maintains identity consistency across frames under real-world conditions such as occlusion, motion blur, and camera movement.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple.svg)
![ByteTrack](https://img.shields.io/badge/Tracker-ByteTrack-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## Pipeline Architecture

```
Input Video
    |
    v
Frame Extraction (OpenCV)
    |
    v
Object Detection (YOLOv8) -----> Ball Detection (SAHI - optional)
    |
    v
Multi-Object Tracking (ByteTrack / BoT-SORT)
    |                                  |
    v                                  v
ID Assignment (Kalman Filter     DeepSORT Re-ID
 + IoU + Hungarian Algorithm)     (optional)
    |
    v
Team Classification (optional) ---> Pose Estimation (optional)
    |
    v
Annotated Output Video + MOTChallenge Tracks + Summary JSON
```

---

## Features

| Feature | Description | Module |
|---------|-------------|--------|
| **Player Detection** | YOLOv8 (n/s/m/l/x) with configurable confidence and NMS thresholds | `detection/detector.py` |
| **Multi-Object Tracking** | ByteTrack with two-stage association (high + low confidence) | `tracking/tracker.py` |
| **BoT-SORT** | Camera motion compensation via sparse optical flow | `configs/tracker/botsort.yaml` |
| **DeepSORT Re-ID** | Appearance-based re-identification using CNN embeddings | `reid/feature_extractor.py` |
| **Team Classification** | Jersey color clustering using K-Means in HSV color space | `reid/team_classifier.py` |
| **Ball Detection** | SAHI tiled inference for small object detection | `detection/ball_detector.py` |
| **Pose Estimation** | YOLOv8-Pose with 17 COCO keypoints + skeleton visualization | `detection/pose_estimator.py` |
| **Evaluation** | MOTA, MOTP, IDF1, ID Switches via py-motmetrics | `scripts/evaluate.py` |
| **Model Optimization** | Export to ONNX, TensorRT, CoreML, OpenVINO | `scripts/optimize_model.py` |

---

## Project Structure

```
sports-tracker/
├── configs/
│   ├── pipeline.yaml              # Master configuration
│   ├── tracker/
│   │   ├── bytetrack.yaml         # ByteTrack hyperparameters
│   │   └── botsort.yaml           # BoT-SORT + camera motion compensation
│   └── detector/
│       └── yolov8m.yaml           # Detector settings
├── src/sports_tracker/
│   ├── __init__.py
│   ├── pipeline.py                # Main orchestrator
│   ├── detection/
│   │   ├── detector.py            # YOLOv8 player detection
│   │   ├── ball_detector.py       # SAHI tiled ball detection
│   │   └── pose_estimator.py      # YOLOv8-Pose skeleton detection
│   ├── tracking/
│   │   └── tracker.py             # ByteTrack / BoT-SORT tracker
│   ├── reid/
│   │   ├── feature_extractor.py   # DeepSORT appearance Re-ID
│   │   └── team_classifier.py     # Jersey color K-Means clustering
│   ├── visualization/
│   │   └── annotator.py           # Bounding boxes, trails, labels, stats
│   └── utils/
│       ├── config.py              # Typed dataclass config loader
│       └── io.py                  # Video read/write utilities
├── scripts/
│   ├── run_tracking.py            # CLI entry point
│   ├── evaluate.py                # MOT metrics evaluation
│   └── optimize_model.py          # ONNX/TensorRT export + benchmarking
├── tests/
│   ├── test_config.py
│   ├── test_io.py
│   └── test_tracker.py
├── notebooks/
│   └── exploration.ipynb          # Step-by-step interactive walkthrough
├── data/raw/                      # Place input videos here
├── outputs/                       # Pipeline outputs (auto-generated)
├── requirements.txt
├── pyproject.toml
└── .gitignore
```

---

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/heygaurav01/sports-tracker.git
cd sports-tracker

# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install core dependencies
pip install -r requirements.txt
```

### 2. Place Your Video

```bash
cp /path/to/your/match.mp4 data/raw/match.mp4
```

### 3. Run Tracking

```bash
# Basic — detection + ByteTrack tracking
python scripts/run_tracking.py --video data/raw/match.mp4

# Full featured
python scripts/run_tracking.py --video data/raw/match.mp4 \
    --model yolov8l.pt \
    --tracker botsort \
    --reid \
    --teams \
    --pose \
    --verbose
```

### 4. View Results

Output is saved to `outputs/<timestamp>_<video_name>/`:
- `tracked_output.mp4` — Annotated video with bounding boxes, IDs, and trails
- `tracks.txt` — MOTChallenge format tracking results
- `summary.json` — Run statistics and configuration

---

## Usage

### CLI Options

```
python scripts/run_tracking.py [OPTIONS]

Options:
  --video PATH              Input video path
  --config PATH             Pipeline config YAML (default: configs/pipeline.yaml)
  --model MODEL             YOLO model: yolov8n/s/m/l/x.pt (default: yolov8m.pt)
  --imgsz SIZE              Input resolution: 640, 1280, 1920 (default: 1280)
  --conf FLOAT              Detection confidence threshold (default: 0.25)
  --device DEVICE           Device: auto, cpu, mps, 0, 1 (default: auto)
  --tracker {bytetrack,botsort}  Tracking algorithm (default: bytetrack)
  --track-buffer INT        Frames to keep lost tracks alive (default: 60)
  --reid                    Enable DeepSORT Re-ID tracking
  --teams                   Enable team classification by jersey color
  --ball                    Enable ball detection (requires SAHI)
  --pose                    Enable pose estimation (YOLOv8-pose)
  --output-dir PATH         Output directory (default: outputs/)
  --no-video                Skip output video generation
  --verbose, -v             Enable debug logging
```

### Example Commands

```bash
# Fast processing with small model
python scripts/run_tracking.py --video match.mp4 --model yolov8n.pt --imgsz 640

# High accuracy with BoT-SORT (camera motion compensation)
python scripts/run_tracking.py --video match.mp4 --model yolov8x.pt --tracker botsort

# Full analysis with all features enabled
python scripts/run_tracking.py --video match.mp4 --reid --teams --pose --ball --verbose

# Custom confidence and track buffer
python scripts/run_tracking.py --video match.mp4 --conf 0.3 --track-buffer 90

# CPU only (no GPU)
python scripts/run_tracking.py --video match.mp4 --device cpu --model yolov8s.pt
```

### Python API

```python
from sports_tracker.utils.config import load_config
from sports_tracker.pipeline import TrackingPipeline

# Load config and run
config = load_config("configs/pipeline.yaml")
config.input.video_path = "data/raw/match.mp4"

pipeline = TrackingPipeline(config)
output_dir = pipeline.run()
```

### Using Individual Components

```python
from sports_tracker.utils.config import DetectorConfig, TrackerConfig
from sports_tracker.utils.io import VideoInfo, frame_generator
from sports_tracker.detection.detector import PlayerDetector
from sports_tracker.tracking.tracker import MultiObjectTracker

# Setup
det_config = DetectorConfig(model="yolov8m.pt", imgsz=1280, confidence=0.25)
detector = PlayerDetector(det_config)

video_info = VideoInfo.from_video_path("match.mp4")
trk_config = TrackerConfig(track_high_thresh=0.35, track_buffer=60)
tracker = MultiObjectTracker(trk_config, video_info)

# Process frames
for frame_idx, frame in frame_generator("match.mp4"):
    detections = detector.detect(frame, frame_idx)
    tracks = tracker.update(detections)

    for box, tid in zip(tracks.boxes, tracks.track_ids):
        print(f"Frame {frame_idx} | Player #{tid} at {box.astype(int)}")
```

---

## How It Works

### Detection: YOLOv8

YOLOv8 processes each frame in a single forward pass through a CNN to output bounding boxes with confidence scores:

```
Input Frame (1280x1280)
    -> Backbone (CSPDarknet) — hierarchical feature extraction
    -> Neck (PANet/FPN) — multi-scale feature fusion
    -> Head (Decoupled) — classification + regression
    -> NMS — remove duplicate boxes
    -> Output: [(x1, y1, x2, y2, confidence, class), ...]
```

### Tracking: ByteTrack

ByteTrack links detections across frames using a two-stage association strategy:

```
1. SPLIT detections into HIGH confidence (>= 0.35) and LOW confidence (0.1 - 0.35)
2. KALMAN PREDICT: project all active tracks forward using constant-velocity model
3. FIRST ASSOCIATION: match high-conf detections to tracks via IoU + Hungarian algorithm
4. SECOND ASSOCIATION: match low-conf detections to remaining unmatched tracks
5. CREATE new tracks from unmatched high-conf detections
6. DELETE tracks lost for more than track_buffer frames
```

This two-stage approach recovers partially occluded players that single-stage trackers miss.

### Kalman Filter (Motion Prediction)

Each track maintains an 8D state vector:

```
State: [x, y, a, h, vx, vy, va, vh]
        |           |
        position    velocities

Predict: x_hat = F * x_prev          (project forward)
Update:  x = x_hat + K * (z - H*x_hat)  (correct with measurement)
```

The Kalman gain `K` balances trust between prediction and measurement based on their uncertainties.

### IoU Matching + Hungarian Algorithm

```
Cost Matrix (tracks x detections):

              Det_A   Det_B   Det_C
Track_1  [   0.1     0.8     0.9  ]    <- 0.1 = high IoU (good match)
Track_2  [   0.7     0.2     0.8  ]
Track_3  [   0.9     0.7     0.15 ]

Hungarian algorithm finds optimal minimum-cost assignment:
  Track_1 -> Det_A  (cost 0.1)
  Track_2 -> Det_B  (cost 0.2)
  Track_3 -> Det_C  (cost 0.15)
```

---

## Configuration

The master config file `configs/pipeline.yaml` controls all settings. Key sections:

```yaml
# Detection
detector:
  model: "yolov8m.pt"
  imgsz: 1280
  confidence: 0.25
  classes: [0]           # 0 = person (COCO)

# Tracking
tracker:
  algorithm: "bytetrack" # or "botsort"
  track_high_thresh: 0.35
  track_buffer: 60       # frames (2 sec at 30fps)
  match_thresh: 0.75

# Optional features (enable as needed)
reid:
  enabled: false
team_classification:
  enabled: false
ball_detection:
  enabled: false
pose_estimation:
  enabled: false
```

---

## Model Selection Guide

| Model | Params | Speed | Accuracy | Best For |
|-------|--------|-------|----------|----------|
| `yolov8n.pt` | 3.2M | Fastest | Good | Real-time on edge devices |
| `yolov8s.pt` | 11.2M | Fast | Better | Balanced, low-power GPU |
| `yolov8m.pt` | 25.9M | Medium | High | **Recommended default** |
| `yolov8l.pt` | 43.7M | Slower | Higher | Wide-angle broadcast footage |
| `yolov8x.pt` | 68.2M | Slowest | Highest | Maximum accuracy, offline |

### Tracker Comparison

| Feature | ByteTrack | BoT-SORT |
|---------|-----------|----------|
| Association | IoU only | IoU + appearance |
| Camera motion compensation | No | Yes (sparse optical flow) |
| Speed | Fastest | ~10-20% slower |
| ID switches (sports) | More | Fewer |
| Best for | Static cameras | Broadcast footage with pan/zoom |

---

## Performance Optimization

### Export to Faster Formats

```bash
# ONNX (cross-platform, ~1.3x faster)
python scripts/optimize_model.py --model yolov8m.pt --format onnx --half

# TensorRT (NVIDIA only, ~2x faster)
python scripts/optimize_model.py --model yolov8m.pt --format engine --half

# Benchmark
python scripts/optimize_model.py --model yolov8m.pt --benchmark

# Export and compare
python scripts/optimize_model.py --model yolov8m.pt --format onnx --half --compare
```

### Expected FPS (YOLOv8m, 1080p)

| Device | FPS (PyTorch) | FPS (TensorRT FP16) |
|--------|--------------|---------------------|
| RTX 3080 | ~90 | ~150 |
| RTX 4090 | ~180 | ~300 |
| Apple M2 (MPS) | ~14 | N/A |
| CPU (i7) | ~4 | N/A |

---

## Evaluation

Compare tracking results against ground truth annotations:

```bash
# Install evaluation dependency
pip install motmetrics

# Run evaluation
python scripts/evaluate.py \
    --gt data/annotations/gt.txt \
    --pred outputs/<run_dir>/tracks.txt
```

### Metrics

| Metric | What It Measures | Target |
|--------|-----------------|--------|
| **MOTA** | Overall tracking accuracy (detection + ID consistency) | > 70% |
| **MOTP** | Localization precision (average IoU of matches) | > 75% |
| **IDF1** | Identity preservation over time | > 65% |
| **ID Switches** | Times an ID incorrectly changes | < 100 |

### Output Format (MOTChallenge)

```
<frame>, <id>, <x>, <y>, <w>, <h>, <confidence>, -1, -1, -1
1, 1, 120.00, 200.00, 50.00, 150.00, 0.9200, -1, -1, -1
1, 2, 400.00, 180.00, 45.00, 140.00, 0.8700, -1, -1, -1
```

---

## Challenges and Limitations

| Challenge | Impact | Mitigation |
|-----------|--------|------------|
| **Occlusion** | ID switches when players overlap | ByteTrack two-stage association + DeepSORT Re-ID |
| **Motion Blur** | Missed detections during fast motion | Lower confidence threshold + increased track buffer |
| **Similar Appearance** | ID swaps between same-team players | BoT-SORT appearance features + jersey color classification |
| **Camera Movement** | Kalman predictions become inaccurate | BoT-SORT camera motion compensation (sparse optical flow) |
| **Small Players** | Missed detections at wide angles | SAHI tiled inference + `imgsz=1280` |

### Known Failure Cases

- ID switching during heavy occlusion (>2 seconds)
- Missed detections in extreme motion blur
- Incorrect re-identification after complete disappearance and re-entry
- Track ID explosion with many false positive detections (filter by track lifetime)

---

## Optional Dependencies

```bash
# DeepSORT Re-ID (--reid flag)
pip install deep-sort-realtime

# Ball detection (--ball flag)
pip install sahi

# Evaluation metrics
pip install motmetrics

# Install all optional dependencies
pip install deep-sort-realtime sahi motmetrics
```

---

## Notebook

An interactive Jupyter notebook is included for step-by-step exploration:

```bash
pip install jupyter matplotlib
jupyter notebook notebooks/exploration.ipynb
```

The notebook walks through:
1. Video loading and frame extraction
2. YOLOv8 detection on a single frame
3. Detection visualization
4. Multi-frame tracking with ID assignment
5. Annotated output with trails
6. Full pipeline execution

---

## Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Expected output:
# tests/test_config.py    - 3 passed
# tests/test_io.py        - 3 passed
# tests/test_tracker.py   - 5 passed
# 11 passed
```

---

## Tech Stack

- **Detection**: [YOLOv8](https://github.com/ultralytics/ultralytics) (Ultralytics)
- **Tracking**: [ByteTrack](https://github.com/ifzhang/ByteTrack) / BoT-SORT via [Supervision](https://github.com/roboflow/supervision)
- **Re-ID**: [DeepSORT](https://github.com/levan92/deep_sort_realtime)
- **Video I/O**: [OpenCV](https://opencv.org/)
- **Visualization**: [Supervision](https://github.com/roboflow/supervision) (Roboflow)
- **Evaluation**: [py-motmetrics](https://github.com/cheind/py-motmetrics)

---

## License

This project is open source and available under the [MIT License](LICENSE).

---

## Acknowledgements

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [ByteTrack](https://github.com/ifzhang/ByteTrack) by Yifu Zhang et al.
- [BoT-SORT](https://github.com/NirAharon/BoT-SORT) by Nir Aharon et al.
- [Roboflow Supervision](https://github.com/roboflow/supervision) for annotation utilities
- [SAHI](https://github.com/obss/sahi) for tiled inference

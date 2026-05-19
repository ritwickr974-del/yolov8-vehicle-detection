# YOLOv8 Vehicle Detection & Traffic Analytics

Real-time multi-class vehicle detection with traffic density estimation,
congestion alerts, CSV logging, and optional virtual line crossing counting.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run on webcam
python main.py --source 0

# 3. Run on a video file
python main.py --source traffic.mp4

# 4. Run with virtual line crossing counter
python main.py --source traffic.mp4 --line

# 5. Run headless (no display window, just save + log)
python main.py --source traffic.mp4 --no-display

# 6. Use a larger model for higher accuracy
python main.py --source traffic.mp4 --weights yolov8m.pt
```

## Project Structure

```
vehicle_detection/
├── main.py              # Entry point
├── config.py            # All tunable parameters
├── requirements.txt
├── utils/
│   ├── detector.py      # YOLOv8 inference wrapper
│   ├── tracker.py       # Centroid-based multi-object tracker
│   ├── analytics.py     # Traffic density & congestion logic
│   ├── visualizer.py    # All OpenCV drawing
│   ├── logger.py        # CSV detection log
│   └── line_counter.py  # Virtual line crossing counter
├── output/
│   └── output_annotated.mp4
└── logs/
    └── detections.csv
```

## Detected Classes

| Class      | COCO ID |
|------------|---------|
| bicycle    | 1       |
| car        | 2       |
| motorcycle | 3       |
| bus        | 5       |
| truck      | 7       |

## Output

**Annotated video** (`output/output_annotated.mp4`):
- Bounding boxes with semi-transparent fill (per-class colour)
- Label: `#ID class confidence`
- Motion trail showing vehicle path
- HUD: FPS, vehicle counts, density label
- Red congestion alert banner when count exceeds threshold
- Yellow virtual line with IN/OUT counters (if `--line`)

**CSV log** (`logs/detections.csv`):
```
frame, timestamp, track_id, class_name, confidence, x1, y1, x2, y2, cx, cy
```

## Configuration (`config.py`)

| Parameter              | Default | Description                          |
|------------------------|---------|--------------------------------------|
| WEIGHTS                | yolov8n.pt | Model size (n/s/m/l/x)           |
| CONF_THRESH            | 0.40    | Minimum detection confidence         |
| DENSITY_LOW            | 5       | Max vehicles for "Low" density       |
| DENSITY_MEDIUM         | 15      | Max vehicles for "Medium" density    |
| CONGESTION_THRESHOLD   | 20      | Triggers congestion alert            |
| MAX_DISAPPEARED        | 30      | Frames before dropping a track       |

## Model Comparison

| Model      | Speed (CPU) | mAP   | Use case            |
|------------|-------------|-------|---------------------|
| yolov8n.pt | ~30 FPS     | 37.3  | Real-time webcam     |
| yolov8s.pt | ~20 FPS     | 44.9  | Balanced             |
| yolov8m.pt | ~12 FPS     | 50.2  | Higher accuracy      |
| yolov8l.pt | ~8 FPS      | 52.9  | Best accuracy        |

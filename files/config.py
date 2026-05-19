"""
config.py — Central configuration for the vehicle detection system.
Edit values here instead of touching source files.
"""

from pathlib import Path
import numpy as np

class Config:
    # ── Model ────────────────────────────────────────────────────────────────
    WEIGHTS       = "yolov8n.pt"   # yolov8n / s / m / l / x
    CONF_THRESH   = 0.50
    IOU_THRESH    = 0.50
    DEVICE        = ""             # "" = auto (GPU if available, else CPU)
    IMG_SIZE      = 640

    # ── Vehicle classes (COCO class IDs) ─────────────────────────────────────
    # 2=car, 3=motorcycle, 5=bus, 7=truck, 1=bicycle
    VEHICLE_CLASSES = {
        1: "bicycle",
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    # ── Tracking ─────────────────────────────────────────────────────────────
    MAX_DISAPPEARED = 10           # frames before dropping a track
    MAX_DISTANCE    = 130          # pixels — max centroid jump per frame

    # ── Traffic density thresholds (vehicle count) ───────────────────────────
    DENSITY_LOW    = 5
    DENSITY_MEDIUM = 15
    CONGESTION_THRESHOLD = 15      # raises alert above this count

    # ── I/O Paths ────────────────────────────────────────────────────────────
    OUTPUT_DIR  = Path("output")
    LOG_PATH    = Path("logs/detections.csv")

    # ── Display colours (BGR) ─────────────────────────────────────────────────
    CLASS_COLORS = {
        "bicycle":    (0,   200, 255),   # yellow
        "car":        (0,   230,  80),   # green
        "motorcycle": (255, 100,   0),   # blue
        "bus":        (80,   80, 255),   # red-orange
        "truck":      (200,   0, 200),   # purple
    }
    ALERT_COLOR  = (0,   0, 255)
    HUD_COLOR    = (220, 220, 220)
    BOX_ALPHA    = 0.25            # bounding box fill transparency

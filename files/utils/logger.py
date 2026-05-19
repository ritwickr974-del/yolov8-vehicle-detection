"""
utils/logger.py — Writes per-frame detection records to a CSV file.

CSV columns:
  frame, timestamp, track_id, class_name, confidence,
  x1, y1, x2, y2, cx, cy
"""

import csv
import time
from pathlib import Path

from utils.tracker import TrackedObject


class DetectionLogger:
    FIELDS = [
        "frame", "timestamp", "track_id", "class_name", "confidence",
        "x1", "y1", "x2", "y2", "cx", "cy",
    ]

    def __init__(self, log_path: Path | str):
        self._path = Path(log_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self._path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.FIELDS)
        self._writer.writeheader()

    def log(self, frame_idx: int, tracked: list[TrackedObject]):
        ts = round(time.time(), 3)
        for obj in tracked:
            x1, y1, x2, y2 = obj.bbox
            cx, cy = obj.centroid
            self._writer.writerow({
                "frame":      frame_idx,
                "timestamp":  ts,
                "track_id":   obj.track_id,
                "class_name": obj.class_name,
                "confidence": f"{obj.confidence:.3f}",
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "cx": cx, "cy": cy,
            })

    def close(self):
        self._fh.close()

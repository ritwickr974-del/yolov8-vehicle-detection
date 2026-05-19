"""
utils/detector.py — YOLOv8 inference wrapper.

Returns a clean list of Detection named-tuples so the rest of the
pipeline never needs to import ultralytics directly.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2


@dataclass
class Detection:
    """Single detected vehicle in one frame."""
    bbox:       tuple[int, int, int, int]  # x1, y1, x2, y2  (pixel coords)
    class_id:   int
    class_name: str
    confidence: float

    @property
    def centroid(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class VehicleDetector:
    """
    Thin wrapper around an Ultralytics YOLO model.
    Filters results to the vehicle classes defined in Config.
    """

    def __init__(self, weights: str, conf: float, cfg):
        from ultralytics import YOLO
        self._model   = YOLO(weights)
        self._conf    = conf
        self._classes = cfg.VEHICLE_CLASSES          # {id: name}
        self._device  = cfg.DEVICE or None
        self._imgsz   = cfg.IMG_SIZE
        print(f"[Detector] Loaded {weights} | classes: {list(cfg.VEHICLE_CLASSES.values())}")

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Run inference and return vehicle detections only."""
        results = self._model.predict(
            source  = frame,
            conf    = self._conf,
            classes = list(self._classes.keys()),
            verbose = False,
            device  = self._device,
            imgsz   = self._imgsz,
        )
        return self._parse(results[0])

    # ── Internal ──────────────────────────────────────────────────────────────

    def _parse(self, result) -> list[Detection]:
        detections = []
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cid   = int(box.cls[0])
            cname = self._classes.get(cid, "unknown")
            conf  = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(Detection(
                bbox       = (x1, y1, x2, y2),
                class_id   = cid,
                class_name = cname,
                confidence = conf,
            ))
        return detections

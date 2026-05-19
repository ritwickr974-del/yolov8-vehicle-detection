"""
utils/tracker.py — Lightweight centroid-based multi-object tracker.

Assigns a stable integer ID to each detected vehicle across frames.
Uses Euclidean distance to associate detections; drops tracks that
have not been matched for MAX_DISAPPEARED frames.
"""

from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass, field
import numpy as np

from utils.detector import Detection


@dataclass
class TrackedObject:
    track_id:   int
    class_name: str
    class_id:   int
    bbox:       tuple[int, int, int, int]
    confidence: float
    centroid:   tuple[int, int]
    age:        int = 0                        # frames alive
    path:       list = field(default_factory=list)   # centroid history


class VehicleTracker:
    """
    Centroid tracker with configurable disappearance tolerance.
    No external dependency — pure Python + NumPy.
    """

    def __init__(self, max_disappeared: int = 30, max_distance: int = 100):
        self._next_id      = 0
        self._objects: OrderedDict[int, TrackedObject] = OrderedDict()
        self._disappeared: dict[int, int] = {}
        self._max_gone    = max_disappeared
        self._max_dist    = max_distance

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, detections: list[Detection], frame=None) -> list[TrackedObject]:
        """Match detections to existing tracks; return all live tracks."""

        # No detections this frame → age out every track
        if not detections:
            for tid in list(self._disappeared):
                self._disappeared[tid] += 1
                if self._disappeared[tid] > self._max_gone:
                    self._deregister(tid)
            return list(self._objects.values())

        # Input centroids from detections
        new_centroids = np.array([d.centroid for d in detections])

        # No existing tracks → register all as new
        if not self._objects:
            for det in detections:
                self._register(det)
            return list(self._objects.values())

        # Match detections to existing tracks by centroid distance
        old_ids       = list(self._objects.keys())
        old_centroids = np.array([o.centroid for o in self._objects.values()])

        # Distance matrix (old × new)
        D = np.linalg.norm(
            old_centroids[:, np.newaxis] - new_centroids[np.newaxis, :],
            axis=2
        )  # shape: (n_old, n_new)

        # Greedy assignment: sort by distance, match smallest first
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for r, c in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] > self._max_dist:
                continue
            tid = old_ids[r]
            det = detections[c]
            self._update_track(tid, det)
            used_rows.add(r)
            used_cols.add(c)

        # Unmatched old tracks → increment disappeared counter
        for r, tid in enumerate(old_ids):
            if r not in used_rows:
                self._disappeared[tid] = self._disappeared.get(tid, 0) + 1
                if self._disappeared[tid] > self._max_gone:
                    self._deregister(tid)

        # Unmatched new detections → register as new tracks
        for c, det in enumerate(detections):
            if c not in used_cols:
                self._register(det)

        return list(self._objects.values())

    # ── Internal ──────────────────────────────────────────────────────────────

    def _register(self, det: Detection):
        obj = TrackedObject(
            track_id   = self._next_id,
            class_name = det.class_name,
            class_id   = det.class_id,
            bbox       = det.bbox,
            confidence = det.confidence,
            centroid   = det.centroid,
            path       = [det.centroid],
        )
        self._objects[self._next_id]     = obj
        self._disappeared[self._next_id] = 0
        self._next_id += 1

    def _deregister(self, tid: int):
        del self._objects[tid]
        del self._disappeared[tid]

    def _update_track(self, tid: int, det: Detection):
        obj = self._objects[tid]
        obj.bbox       = det.bbox
        obj.centroid   = det.centroid
        obj.confidence = det.confidence
        obj.class_name = det.class_name
        obj.age       += 1
        obj.path.append(det.centroid)
        if len(obj.path) > 40:          # keep last 40 positions
            obj.path.pop(0)
        self._disappeared[tid] = 0

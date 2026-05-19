"""
utils/analytics.py — Per-frame and cumulative traffic analytics.

Computes:
  • Instantaneous vehicle count (total + per class)
  • Traffic density label (Low / Medium / High)
  • Congestion alert flag
  • Running totals across the whole session
"""

from __future__ import annotations
from collections import defaultdict

from utils.tracker import TrackedObject


class TrafficAnalytics:
    def __init__(self, cfg):
        self._cfg = cfg

        # Instantaneous (current frame)
        self.current_count:       int  = 0
        self.current_class_counts: dict[str, int] = defaultdict(int)
        self.density_label:        str  = "Low"
        self.congestion_alert:     bool = False

        # Running totals (unique track IDs ever seen)
        self._seen_ids: set[int] = set()
        self.total_unique:        int  = 0
        self.total_class_counts:  dict[str, int] = defaultdict(int)

    # ── Per-frame update ──────────────────────────────────────────────────────

    def update(self, tracked: list[TrackedObject], frame_shape: tuple):
        """Call once per frame with the current tracked objects."""
        self.current_count = len(tracked)
        counts = defaultdict(int)

        for obj in tracked:
            counts[obj.class_name] += 1
            if obj.track_id not in self._seen_ids:
                self._seen_ids.add(obj.track_id)
                self.total_class_counts[obj.class_name] += 1

        self.current_class_counts = dict(counts)
        self.total_unique          = len(self._seen_ids)
        self.density_label         = self._density(self.current_count)
        self.congestion_alert      = self.current_count >= self._cfg.CONGESTION_THRESHOLD

    # ── Summaries ─────────────────────────────────────────────────────────────

    def print_summary(self):
        print(f"  Total unique vehicles detected : {self.total_unique}")
        print(f"  Breakdown by class:")
        for cls, n in sorted(self.total_class_counts.items()):
            print(f"    {cls:<12} {n}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _density(self, count: int) -> str:
        if count <= self._cfg.DENSITY_LOW:
            return "Low"
        elif count <= self._cfg.DENSITY_MEDIUM:
            return "Medium"
        else:
            return "High"

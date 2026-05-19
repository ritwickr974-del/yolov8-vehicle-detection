"""
utils/line_counter.py — Virtual line crossing counter.

Detects when a vehicle's centroid crosses a user-defined line segment
and increments IN or OUT counters based on the direction of crossing.

Algorithm:
  • Records the centroid on the previous frame (prev_centroids).
  • On each frame, checks if the vector (prev → curr) crosses the line.
  • Uses the 2D cross-product sign to determine which side the vehicle
    came from (IN vs OUT).
"""

from __future__ import annotations
from dataclasses import dataclass, field

from utils.tracker import TrackedObject


@dataclass
class LineCounter:
    pt1: tuple[int, int]    # (x1, y1) — start of the virtual line
    pt2: tuple[int, int]    # (x2, y2) — end of the virtual line
    count_in:  int = 0
    count_out: int = 0

    # private: {track_id: last_centroid}
    _prev: dict = field(default_factory=dict)

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self, tracked: list[TrackedObject]):
        current_ids = {obj.track_id for obj in tracked}

        # Remove stale tracks
        for tid in list(self._prev):
            if tid not in current_ids:
                del self._prev[tid]

        lx1, ly1 = self.pt1
        lx2, ly2 = self.pt2

        for obj in tracked:
            tid  = obj.track_id
            curr = obj.centroid

            if tid in self._prev:
                prev = self._prev[tid]
                if self._segments_cross(prev, curr, (lx1, ly1), (lx2, ly2)):
                    side = self._cross_product(
                        (lx2 - lx1, ly2 - ly1),
                        (curr[0] - prev[0], curr[1] - prev[1])
                    )
                    if side > 0:
                        self.count_in  += 1
                    else:
                        self.count_out += 1

            self._prev[tid] = curr

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _cross_product(v1: tuple, v2: tuple) -> float:
        return v1[0] * v2[1] - v1[1] * v2[0]

    def _segments_cross(
        self,
        p1: tuple, p2: tuple,
        p3: tuple, p4: tuple,
    ) -> bool:
        """Return True if segment p1-p2 crosses segment p3-p4."""
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])
        return (
            ccw(p1, p3, p4) != ccw(p2, p3, p4) and
            ccw(p1, p2, p3) != ccw(p1, p2, p4)
        )

    def print_summary(self):
        print(f"  Line crossings — IN: {self.count_in}   OUT: {self.count_out}")

"""
utils/visualizer.py — All OpenCV drawing operations in one place.

Draws:
  • Bounding boxes (semi-transparent fill + border)
  • Label (class name + confidence + track ID)
  • Motion trail
  • HUD overlay (FPS, counts, density, congestion alert)
  • Virtual line (if line_counter is provided)
"""

from __future__ import annotations
import cv2
import numpy as np

from utils.tracker import TrackedObject
from utils.analytics import TrafficAnalytics
from utils.line_counter import LineCounter


class Visualizer:
    def __init__(self, cfg):
        self._cfg = cfg

    # ── Main entry ────────────────────────────────────────────────────────────

    def draw(
        self,
        frame:        np.ndarray,
        tracked:      list[TrackedObject],
        analytics:    TrafficAnalytics,
        fps:          float,
        line_counter: LineCounter | None = None,
    ) -> np.ndarray:

        overlay = frame.copy()

        # Draw each tracked vehicle
        for obj in tracked:
            self._draw_vehicle(overlay, obj)

        # Blend transparent fills back onto original
        frame = cv2.addWeighted(overlay, self._cfg.BOX_ALPHA,
                                frame,  1 - self._cfg.BOX_ALPHA, 0)

        # Solid box border + label (drawn after blend so they're crisp)
        for obj in tracked:
            self._draw_label(frame, obj)
            self._draw_trail(frame, obj)

        # Virtual line
        if line_counter is not None:
            self._draw_line(frame, line_counter)

        # HUD
        self._draw_hud(frame, analytics, fps)

        # Congestion alert banner
        if analytics.congestion_alert:
            self._draw_alert(frame)

        return frame

    # ── Vehicle box ──────────────────────────────────────────────────────────

    def _draw_vehicle(self, overlay: np.ndarray, obj: TrackedObject):
        color = self._cfg.CLASS_COLORS.get(obj.class_name, (200, 200, 200))
        x1, y1, x2, y2 = obj.bbox
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)  # filled (transparent after blend)

    def _draw_label(self, frame: np.ndarray, obj: TrackedObject):
        color = self._cfg.CLASS_COLORS.get(obj.class_name, (200, 200, 200))
        x1, y1, x2, y2 = obj.bbox

        # Solid border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label background pill
        label = f"#{obj.track_id} {obj.class_name} {obj.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        pad  = 4
        ly1  = max(y1 - th - pad * 2, 0)
        ly2  = y1
        cv2.rectangle(frame, (x1, ly1), (x1 + tw + pad * 2, ly2), color, -1)
        cv2.putText(frame, label,
                    (x1 + pad, ly2 - pad),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)

    def _draw_trail(self, frame: np.ndarray, obj: TrackedObject):
        pts = obj.path
        if len(pts) < 2:
            return
        color = self._cfg.CLASS_COLORS.get(obj.class_name, (200, 200, 200))
        for i in range(1, len(pts)):
            alpha = i / len(pts)
            c = tuple(int(v * alpha) for v in color)
            cv2.line(frame, pts[i - 1], pts[i], c, 1, cv2.LINE_AA)

    # ── HUD overlay ──────────────────────────────────────────────────────────

    def _draw_hud(self, frame: np.ndarray, analytics: TrafficAnalytics, fps: float):
        h, w = frame.shape[:2]
        panel_h = 28
        panel_w = 340
        margin  = 10

        # Semi-transparent dark background
        overlay = frame.copy()
        cv2.rectangle(overlay, (margin, margin),
                      (margin + panel_w, margin + panel_h * 5 + 10), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        color = self._cfg.HUD_COLOR
        cfg   = self._cfg

        def txt(line_no, text):
            y = margin + 20 + line_no * panel_h
            cv2.putText(frame, text, (margin + 10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.60, color, 1, cv2.LINE_AA)

        txt(0, f"FPS: {fps:.1f}")
        txt(1, f"Vehicles now: {analytics.current_count}  |  Total: {analytics.total_unique}")
        txt(2, f"Density: {analytics.density_label}")

        # Per-class counts
        class_str = "  ".join(
            f"{cls[0].upper()}{cls[1:3]}:{n}"
            for cls, n in sorted(analytics.current_class_counts.items())
        )
        txt(3, class_str if class_str else "No vehicles")

    # ── Congestion alert banner ───────────────────────────────────────────────

    def _draw_alert(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        banner_h = 44
        overlay  = frame.copy()
        cv2.rectangle(overlay, (0, h - banner_h), (w, h), (0, 0, 180), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        msg = "! CONGESTION ALERT — High vehicle density detected !"
        (tw, _), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        tx = (w - tw) // 2
        cv2.putText(frame, msg, (tx, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    # ── Virtual line ─────────────────────────────────────────────────────────

    def _draw_line(self, frame: np.ndarray, lc: LineCounter):
        cv2.line(frame, lc.pt1, lc.pt2, (0, 255, 255), 2)
        label = f"Crossed IN: {lc.count_in}   OUT: {lc.count_out}"
        cv2.putText(frame, label, (lc.pt1[0] + 10, lc.pt1[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

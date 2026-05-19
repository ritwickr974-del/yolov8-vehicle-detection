"""
YOLOv8-Based Multi-Class Vehicle Detection & Real-Time Traffic Analytics
========================================================================
Usage:
  python main.py --source 0               # webcam
  python main.py --source video.mp4       # video file
  python main.py --source video.mp4 --line  # with virtual line crossing
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import time
import argparse
from pathlib import Path

from utils.detector import VehicleDetector
from utils.tracker import VehicleTracker
from utils.analytics import TrafficAnalytics
from utils.logger import DetectionLogger
from utils.visualizer import Visualizer
from utils.line_counter import LineCounter
from config import Config


def parse_args():
    parser = argparse.ArgumentParser(description="Vehicle Detection & Traffic Analytics")
    parser.add_argument("--source",   type=str, default="0",        help="Video source (0=webcam, path to video)")
    parser.add_argument("--weights",  type=str, default="yolov8n.pt",help="YOLOv8 model weights")
    parser.add_argument("--conf",     type=float, default=0.4,       help="Confidence threshold (0-1)")
    parser.add_argument("--line",     action="store_true",           help="Enable virtual line crossing counter")
    parser.add_argument("--no-save",  action="store_true",           help="Disable saving output video")
    parser.add_argument("--no-display",action="store_true",          help="Run headless (no window)")
    return parser.parse_args()


def open_source(source: str):
    """Open video capture from webcam index or file path."""
    src = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")
    return cap


def build_writer(cap, out_path: Path) -> cv2.VideoWriter:
    w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    return cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))


def main():
    args  = parse_args()
    cfg   = Config()

    # ── Components ──────────────────────────────────────────────────────────
    detector  = VehicleDetector(weights=args.weights, conf=args.conf, cfg=cfg)
    tracker   = VehicleTracker()
    analytics = TrafficAnalytics(cfg=cfg)
    logger    = DetectionLogger(cfg.LOG_PATH)
    viz       = Visualizer(cfg=cfg)

    # ── Video I/O ────────────────────────────────────────────────────────────
    cap        = open_source(args.source)
    frame_w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if not args.no_save:
        cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = cfg.OUTPUT_DIR / "output_annotated.mp4"
        writer   = build_writer(cap, out_path)
        print(f"[INFO] Saving output to: {out_path}")

    # ── Optional line counter ────────────────────────────────────────────────
    line_counter = None
    if args.line:
        # Horizontal line at 60 % of frame height
        y_line = int(frame_h * 0.60)
        line_counter = LineCounter(
            pt1=(0, y_line),
            pt2=(frame_w, y_line)
        )
        print(f"[INFO] Virtual line enabled at y={y_line}")

    # ── Main loop ────────────────────────────────────────────────────────────
    fps_tracker = FPSTracker()
    frame_idx   = 0
    print("[INFO] Starting detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] Stream ended.")
            break

        frame_idx += 1
        fps_tracker.tick()

        # 1. Detect vehicles
        detections = detector.detect(frame)          # list[Detection]

        # 2. Track (assigns stable IDs)
        tracked = tracker.update(detections, frame)  # list[TrackedObject]

        # 3. Line crossing (optional)
        if line_counter:
            line_counter.update(tracked)

        # 4. Analytics  (density, congestion, per-class counts)
        analytics.update(tracked, frame.shape)

        # 5. Log to CSV
        logger.log(frame_idx, tracked)

        # 6. Draw overlays
        frame = viz.draw(
            frame       = frame,
            tracked     = tracked,
            analytics   = analytics,
            fps         = fps_tracker.fps,
            line_counter= line_counter,
        )

        # 7. Write / display
        if writer:
            writer.write(frame)

        if not args.no_display:
            cv2.imshow("Vehicle Detection — press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    # ── Cleanup ──────────────────────────────────────────────────────────────
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    logger.close()

    print("\n[SUMMARY]")
    analytics.print_summary()
    if line_counter:
        line_counter.print_summary()
    print(f"[INFO] CSV log saved to: {cfg.LOG_PATH}")


# ── FPS helper ───────────────────────────────────────────────────────────────

class FPSTracker:
    def __init__(self, window: int = 30):
        self._times: list = []
        self._window = window
        self.fps = 0.0

    def tick(self):
        self._times.append(time.perf_counter())
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) > 1:
            elapsed = self._times[-1] - self._times[0]
            self.fps = (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0


if __name__ == "__main__":
    main()

"""
evaluate.py — Analyze detection log after a run.
Usage:  python evaluate.py
Output: prints summary + saves density_plot.png
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

CSV_PATH = "logs/detections.csv"

# ── Load ──────────────────────────────────────────────────────────────────────
if not os.path.exists(CSV_PATH):
    print(f"[ERROR] CSV not found at {CSV_PATH}")
    print("Make sure you have run main.py at least once.")
    exit()

df = pd.read_csv(CSV_PATH)
print(f"\n{'='*50}")
print("  VEHICLE DETECTION — EVALUATION REPORT")
print(f"{'='*50}")

# ── Basic stats ───────────────────────────────────────────────────────────────
total_frames     = df["frame"].nunique()
total_detections = len(df)
unique_vehicles  = df["track_id"].nunique()

print(f"\n[OVERVIEW]")
print(f"  Total frames processed   : {total_frames}")
print(f"  Total detections logged  : {total_detections}")
print(f"  Unique vehicles tracked  : {unique_vehicles}")
print(f"  Avg detections per frame : {total_detections / total_frames:.2f}")

# ── Per-class breakdown ───────────────────────────────────────────────────────
print(f"\n[CLASS BREAKDOWN]")
class_summary = df.groupby("class_name").agg(
    unique_vehicles = ("track_id", "nunique"),
    total_detections= ("track_id", "count"),
    avg_confidence  = ("confidence", "mean"),
    min_confidence  = ("confidence", "min"),
    max_confidence  = ("confidence", "max"),
).round(3)
print(class_summary.to_string())

# ── Confidence analysis ───────────────────────────────────────────────────────
print(f"\n[CONFIDENCE ANALYSIS]")
print(f"  Overall mean confidence  : {df['confidence'].mean():.3f}")
print(f"  Low confidence (<0.50)   : {(df['confidence'] < 0.50).sum()} detections")
print(f"  High confidence (>0.80)  : {(df['confidence'] > 0.80).sum()} detections")

# ── Peak traffic ──────────────────────────────────────────────────────────────
per_frame = df.groupby("frame")["track_id"].count()
peak_frame = per_frame.idxmax()
peak_count = per_frame.max()
print(f"\n[TRAFFIC PEAKS]")
print(f"  Peak vehicle count       : {peak_count} (frame {peak_frame})")
print(f"  Frames with 0 vehicles   : {(per_frame == 0).sum()}")
print(f"  Frames above congestion  : {(per_frame >= 20).sum()} (threshold=20)")

# ── Plots ─────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
fig.suptitle("Vehicle Detection — Evaluation Report", fontsize=14, fontweight="bold")

# 1. Traffic density over time
ax = axes[0, 0]
ax.plot(per_frame.index, per_frame.values, color="#1a9e5c", linewidth=1.2)
ax.axhline(y=20, color="red", linestyle="--", linewidth=1, label="Congestion threshold")
ax.fill_between(per_frame.index, per_frame.values, alpha=0.15, color="#1a9e5c")
ax.set_title("Traffic Density Over Time")
ax.set_xlabel("Frame")
ax.set_ylabel("Vehicle count")
ax.legend()
ax.grid(True, alpha=0.3)

# 2. Class distribution (bar)
ax = axes[0, 1]
class_counts = df.groupby("class_name")["track_id"].nunique().sort_values(ascending=False)
colors = ["#50e600", "#c800c8", "#5050ff", "#ff6400", "#ffc800"]
ax.bar(class_counts.index, class_counts.values, color=colors[:len(class_counts)])
ax.set_title("Unique Vehicles by Class")
ax.set_xlabel("Class")
ax.set_ylabel("Unique vehicles")
ax.grid(True, alpha=0.3, axis="y")

# 3. Confidence distribution
ax = axes[1, 0]
ax.hist(df["confidence"], bins=30, color="#378ADD", edgecolor="white", linewidth=0.5)
ax.axvline(x=df["confidence"].mean(), color="red", linestyle="--",
           label=f"Mean: {df['confidence'].mean():.2f}")
ax.set_title("Confidence Score Distribution")
ax.set_xlabel("Confidence")
ax.set_ylabel("Count")
ax.legend()
ax.grid(True, alpha=0.3)

# 4. Detections per class over time (rolling)
ax = axes[1, 1]
for cls in df["class_name"].unique():
    cls_per_frame = df[df["class_name"] == cls].groupby("frame")["track_id"].count()
    cls_per_frame = cls_per_frame.reindex(range(1, total_frames + 1), fill_value=0)
    ax.plot(cls_per_frame.index,
            cls_per_frame.rolling(15, min_periods=1).mean(),
            label=cls, linewidth=1.2)
ax.set_title("Per-Class Count Over Time (rolling avg)")
ax.set_xlabel("Frame")
ax.set_ylabel("Count")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
out_path = "logs/evaluation_report.png"
plt.savefig(out_path, dpi=150, bbox_inches="tight")
print(f"\n[OUTPUT] Report chart saved to: {out_path}")
plt.show()
print(f"{'='*50}\n")

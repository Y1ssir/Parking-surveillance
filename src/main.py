"""
main.py - reads the video, runs the detector and the rules, shows the result.

Run from the project root:
    python src/main.py data/raw_videos/test2.mp4
Press q to quit.
"""
import os
import sys
import time
from collections import Counter

import cv2

from detector import Detector
from rules import RuleEngine, RuleConfig
from alerts import AlertManager

# ----------------------------------------------------------------- settings
VIDEO = sys.argv[1] if len(sys.argv) > 1 else "data/raw_videos/test2.mp4"
FRAME_SKIP = 2          # process 1 frame out of N (faster, timing stays correct)
MODEL_PATH = next((p for p in (
    "best_elevated.onnx",
    "best_elevated.pt",
    "best_elevated2.onnx",
    "final_model.onnx",
    "best_topdown.pt",
) if os.path.exists(p)), "yolov8n.pt")
SHOW = True             # set False to run without a window

# Polygon(s) in pixels of the RESIZED frame (1280 wide). EDIT for your video.
ZONES = []

# Small values so that short test clips can trigger events. Increase later.
CFG = RuleConfig(
    zones=ZONES,
    min_track_age=1.0,
    loiter_seconds=5,
    loiter_radius=80,
    parked_seconds=2,
    parked_move_px=15,
    interact_seconds=3,
    interact_margin=40,
    cooldown=10,
)
# --------------------------------------------------------------------------


def draw(frame, detections, engine, banner):
    for z in engine.zones:
        cv2.polylines(frame, [z], True, (0, 0, 255), 2)
    for d in detections:
        x1, y1, x2, y2 = map(int, d.box)
        if d.track_id in engine.parked:
            color = (0, 165, 255)      # orange = parked vehicle
        elif d.kind == "person":
            color = (255, 0, 0)        # blue   = person
        else:
            color = (0, 255, 0)        # green  = moving vehicle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{d.kind[0].upper()}{d.track_id}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if banner:
        cv2.putText(frame, banner, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)


def main():
    cap = cv2.VideoCapture(VIDEO)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"Video: {VIDEO} | model: {MODEL_PATH} | FPS: {fps:.2f} | frames: {int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}")

    detector, engine, alerts = Detector(model_path=MODEL_PATH), RuleEngine(CFG), AlertManager()
    counts, banner, banner_until = Counter(), "", 0.0
    frame_idx, processed, start = 0, 0, time.time()
    writer = None

    while True:
        if not cap.grab():
            break
        frame_idx += 1
        if (frame_idx - 1) % FRAME_SKIP:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break

        t = (frame_idx - 1) / fps
        frame, detections = detector.process(frame)
        events = engine.update(t, detections)
        processed += 1

        for e in events:
            counts[e.kind] += 1
            print(f"[{t:7.1f}s] ALERT {e.kind:<20} id={e.track_id:<4} {e.detail}")
            banner, banner_until = f"{e.kind.upper()} id={e.track_id}", t + 2.0
        if t > banner_until:
            banner = ""

        draw(frame, detections, engine, banner)
        for e in events:
            alerts.handle(e, frame)          # annotated snapshot + CSV line

        if writer is None:                   # result video for the demo
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter("outputs/result.mp4",
                                     cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / FRAME_SKIP, (w, h))
        writer.write(frame)

        if SHOW:
            cv2.imshow("Surveillance", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    alerts.close()
    cv2.destroyAllWindows()
    elapsed = time.time() - start
    print(f"Processed {processed} frames at {processed / elapsed:.1f} FPS")
    print("Events:", dict(counts) or "none")


if __name__ == "__main__":
    main()
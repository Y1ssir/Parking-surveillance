"""alerts.py - saves a snapshot and a CSV log line for each event."""
import csv
import os
import cv2


class AlertManager:
    def __init__(self, out_dir="outputs"):
        self.snap_dir = os.path.join(out_dir, "snapshots")
        os.makedirs(self.snap_dir, exist_ok=True)
        log_path = os.path.join(out_dir, "alerts.csv")
        is_new = not os.path.exists(log_path)
        self.file = open(log_path, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if is_new:
            self.writer.writerow(["video_time_s", "kind", "track_id", "detail", "snapshot"])

    def handle(self, event, frame):
        name = f"{event.kind}_id{event.track_id}_{event.t:.1f}s.jpg"
        path = os.path.join(self.snap_dir, name)
        cv2.imwrite(path, frame)
        self.writer.writerow([round(event.t, 1), event.kind, event.track_id,
                              event.detail, path])
        self.file.flush()

    def close(self):
        self.file.close()
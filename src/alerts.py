"""alerts.py - saves a snapshot and a CSV log line for each event."""
import csv
import os
import cv2


class AlertManager:
    def __init__(self, out_dir="outputs"):
        self.out_dir = out_dir
        self.snap_dir = os.path.join(out_dir, "snapshots")
        os.makedirs(self.snap_dir, exist_ok=True)
        log_path = os.path.join(out_dir, "alerts.csv")
        is_new = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
        self.file = open(log_path, "a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        if is_new:
            self.writer.writerow(["video_time_s", "kind", "track_id", "detail", "snapshot"])
            self.file.flush()

    def _snapshot_path(self, event):
        other = getattr(event, "other_id", None)
        extra = f"_v{other}" if other is not None else ""
        base = f"{event.kind}_id{event.track_id}{extra}_{event.t:.1f}s"
        path = os.path.join(self.snap_dir, base + ".jpg")
        n = 2
        while os.path.exists(path):
            path = os.path.join(self.snap_dir, f"{base}_{n}.jpg")
            n += 1
        return path

    def handle(self, event, frame):
        path = self._snapshot_path(event)
        ok = cv2.imwrite(path, frame)
        if not ok:
            path = ""
        self.writer.writerow([round(event.t, 1), event.kind, event.track_id,
                              event.detail, path])
        self.file.flush()

    def close(self):
        if self.file is not None and not self.file.closed:
            self.file.close()

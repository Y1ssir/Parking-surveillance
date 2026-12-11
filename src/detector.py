from dataclasses import dataclass
import cv2
from ultralytics import YOLO

PERSON_ID = 0
VEHICLE_IDS = [2, 3, 5, 7]
PERSON_NAMES = {"person", "pedestrian", "people"}
VEHICLE_NAMES = {"vehicle", "car", "motorcycle", "bus", "truck", "van", "tricycle", "awning-tricycle", "motor"}


@dataclass
class Detection:
    track_id: int
    kind: str #category of the detected element
    label: str #type of the detected element
    conf: float #confidence score
    box: tuple #box coordinates
    center: tuple #center of the box coordinates
    foot: tuple #bottom center of the box coordinates(used to track human feets)

class Detector:
    def __init__(self, model_path="yolov8n.pt", conf=0.4, imgsz=960,
                 max_width=1280, min_box_height=18, tracker="bytetrack.yaml"):
        self.model = YOLO(model_path)
        self.conf = conf
        self.imgsz = imgsz
        self.max_width = max_width
        self.min_box_height = min_box_height
        self.tracker = tracker
        self.person_ids, self.vehicle_ids = self._resolve_classes()
        self.target_classes = sorted(self.person_ids | self.vehicle_ids)

    def _resolve_classes(self):
        names = getattr(self.model, "names", None)
        if not isinstance(names, dict):
            return {PERSON_ID}, set(VEHICLE_IDS)
        p_ids = {cid for cid, name in names.items() if str(name).lower() in PERSON_NAMES}
        v_ids = {cid for cid, name in names.items() if str(name).lower() in VEHICLE_NAMES}
        if not p_ids and not v_ids:
            return {PERSON_ID}, set(VEHICLE_IDS)
        return p_ids, v_ids

    def _resize(self, frame):
        h, w = frame.shape[:2]
        if w > self.max_width:
            frame = cv2.resize(frame, (self.max_width, int(h * self.max_width / w)))
        return frame

    def process(self, frame):
        frame = self._resize(frame)
        results = self.model.track(
            frame, persist=True, classes=self.target_classes,
            tracker=self.tracker, conf=self.conf, imgsz=self.imgsz, verbose=False,
        )
        boxes = results[0].boxes
        detections = []
        if boxes is None or boxes.xyxy is None or len(boxes) == 0:
            return frame, detections
        # Tracking can fail on a frame; still return the boxes so cars/people are not dropped.
        track_ids = boxes.id if boxes.id is not None else [None] * len(boxes)

        for box, tid, cls, conf in zip(boxes.xyxy, track_ids, boxes.cls, boxes.conf):
            x1, y1, x2, y2 = box.tolist()
            if (y2 - y1) < self.min_box_height:
                continue
            cls = int(cls)
            detections.append(Detection(
                track_id=int(tid) if tid is not None else -1,
                kind="person" if cls in self.person_ids else "vehicle",
                label=self.model.names[cls],
                conf=float(conf),
                box=(x1, y1, x2, y2),
                center=((x1 + x2) / 2, (y1 + y2) / 2),
                foot=((x1 + x2) / 2, y2),
            ))
        return frame, detections


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "data/raw_videos/test2.mp4"
    cap = cv2.VideoCapture(path)
    det = Detector()
    for i in range(30):
        ok, frame = cap.read()
        if not ok:
            break
        _, dets = det.process(frame)
        print(f"frame {i}: {len(dets)} objects, "
              f"{sum(d.kind == 'person' for d in dets)} persons")
    cap.release()

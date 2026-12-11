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


def _num(val):
    """Python scalar from a tensor / numpy value, or None."""
    if val is None:
        return None
    if hasattr(val, "item"):
        val = val.item()
    return val


def _names_map(names):
    if isinstance(names, dict):
        out = {}
        for k, v in names.items():
            try:
                out[int(k)] = str(v)
            except (TypeError, ValueError):
                continue
        return out
    if isinstance(names, (list, tuple)):
        return {i: str(n) for i, n in enumerate(names)}
    return None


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
        names = _names_map(getattr(self.model, "names", None))
        if not names:
            return {PERSON_ID}, set(VEHICLE_IDS)
        p_ids = {cid for cid, name in names.items() if name.lower() in PERSON_NAMES}
        v_ids = {cid for cid, name in names.items() if name.lower() in VEHICLE_NAMES}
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
        detections = []
        if not results or results[0].boxes is None or results[0].boxes.xyxy is None:
            return frame, detections
        boxes = results[0].boxes
        if len(boxes) == 0:
            return frame, detections

        # No track ids this frame: do not invent a shared id (-1). Rules would
        # merge every untracked box into one fake object.
        if boxes.id is None:
            return frame, detections

        names = _names_map(self.model.names) or {}
        for box, tid, cls, conf in zip(boxes.xyxy, boxes.id, boxes.cls, boxes.conf):
            tid = _num(tid)
            if tid is None:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.tolist())
            if (y2 - y1) < self.min_box_height:
                continue
            cls = int(_num(cls))
            if cls in self.person_ids:
                kind = "person"
            elif cls in self.vehicle_ids:
                kind = "vehicle"
            else:
                continue
            detections.append(Detection(
                track_id=int(tid),
                kind=kind,
                label=names.get(cls, str(cls)),
                conf=float(_num(conf)),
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

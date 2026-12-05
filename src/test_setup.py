import time
import cv2
from ultralytics import YOLO

model=YOLO('yolov8n.pt')

cap = cv2.VideoCapture("data/raw_videos/test4.mp4")
if not cap.isOpened():
    raise SystemExit("Could not open video: data/raw_videos/test.mp4")

print("Video size:", int(cap.get(3)), "x", int(cap.get(4)), "| FPS:", cap.get(5))

frames, start = 0, time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Shrink big frames (4K) so it runs fast on CPU
    h, w = frame.shape[:2]
    if w > 1280:
        frame = cv2.resize(frame, (1280, int(h * 1280 / w)))

    results = model.track(frame, persist=True, classes=[0, 2, 3, 5, 7],
                          tracker="bytetrack.yaml", verbose=False)
    cv2.imshow("Setup test", results[0].plot())
    frames += 1
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("p"):
        cv2.waitKey(0)     

cap.release()
cv2.destroyAllWindows()
print(f"Processed {frames} frames at {frames / (time.time() - start):.1f} FPS")
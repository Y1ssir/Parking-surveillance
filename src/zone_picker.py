"""
zone_picker.py - click points on the first frame to define a restricted zone.
Left click = add point | Enter = print the zone | r = reset | q = quit
Run: python src/zone_picker.py data/raw_videos/test.mp4
"""
import sys
import cv2
import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "data/raw_videos/test.mp4"
cap = cv2.VideoCapture(path)
ok, frame = cap.read()
cap.release()
if not ok:
    raise SystemExit(f"Could not read {path}")

h, w = frame.shape[:2]
if w > 1280:                       # same resize as detector.py
    frame = cv2.resize(frame, (1280, int(h * 1280 / w)))

points = []

def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        points.append((x, y))

cv2.namedWindow("Zone picker")
cv2.setMouseCallback("Zone picker", on_click)

while True:
    view = frame.copy()
    for p in points:
        cv2.circle(view, p, 5, (0, 0, 255), -1)
    if len(points) > 1:
        cv2.polylines(view, [np.array(points, np.int32)], True, (0, 0, 255), 2)
    cv2.imshow("Zone picker", view)
    key = cv2.waitKey(20) & 0xFF
    if key == 13:                  # Enter
        print("ZONES =", [points])
    elif key == ord("r"):
        points.clear()
    elif key == ord("q"):
        break
cv2.destroyAllWindows()
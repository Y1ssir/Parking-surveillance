"""
prepare_dataset.py - extract diverse frames from surveillance video(s) and
generate a YOLO-format starter dataset (train/val + data.yaml) for fine-tuning.

Classes:
    0: person
    1: vehicle

Usage:
    python training/prepare_dataset.py --video data/raw_videos/test.mp4 --out data/finetune_topdown
"""
import argparse
import os
import random
import shutil
import cv2
import numpy as np
from ultralytics import YOLO

COCO_PERSON = {0}
COCO_VEHICLES = {2, 3, 5, 7}  # car, motorcycle, bus, truck


def clip_and_yolo(box, w, h):
    x1, y1, x2, y2 = box
    x1, y1 = max(0.0, x1), max(0.0, y1)
    x2, y2 = min(float(w), x2), min(float(h), y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 6:
        return None
    cx = (x1 + x2) / 2.0 / w
    cy = (y1 + y2) / 2.0 / h
    return cx, cy, bw / w, bh / h


def nms_boxes(items, iou_thresh=0.5):
    """Simple greedy NMS per class. items: list of (cls_id, conf, (x1, y1, x2, y2))."""
    if not items:
        return []
    out = []
    for cls_id in sorted({it[0] for it in items}):
        cls_items = sorted([it for it in items if it[0] == cls_id], key=lambda x: -x[1])
        kept = []
        for it in cls_items:
            ax1, ay1, ax2, ay2 = it[2]
            a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
            keep = True
            for k in kept:
                bx1, by1, bx2, by2 = k[2]
                ix1, iy1 = max(ax1, bx1), max(ay1, by1)
                ix2, iy2 = min(ax2, bx2), min(ay2, by2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                union = a_area + b_area - inter
                if union > 0 and inter / union > iou_thresh:
                    keep = False
                    break
            if keep:
                kept.append(it)
        out.extend(kept)
    return out


def auto_label_frame(model, frame, conf=0.20, imgsz=960, tile=True):
    """Run model on full frame + optional 2x2 overlapping tiles to catch small top-down objects."""
    h, w = frame.shape[:2]
    raw = []

    def run_crop(img, ox, oy):
        res = model.predict(img, classes=[0, 2, 3, 5, 7], conf=conf, imgsz=imgsz, verbose=False)[0]
        for box, cls, c in zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf):
            cls = int(cls)
            target_cls = 0 if cls in COCO_PERSON else 1 if cls in COCO_VEHICLES else None
            if target_cls is None:
                continue
            x1, y1, x2, y2 = box.tolist()
            raw.append((target_cls, float(c), (x1 + ox, y1 + oy, x2 + ox, y2 + oy)))

    run_crop(frame, 0, 0)
    if tile and max(w, h) >= 1280:
        ov = 0.15
        mw, mh = int(w * (0.5 + ov)), int(h * (0.5 + ov))
        offsets = [(0, 0), (w - mw, 0), (0, h - mh), (w - mw, h - mh)]
        for ox, oy in offsets:
            run_crop(frame[oy:oy + mh, ox:ox + mw], ox, oy)

    labels = []
    for cls_id, _, box in nms_boxes(raw):
        yolo_box = clip_and_yolo(box, w, h)
        if yolo_box is not None:
            cx, cy, bw, bh = yolo_box
            labels.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return labels


def extract_frames(video_path, max_frames=60, min_diff=2.0, max_width=1920):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // (max_frames * 2))

    frames = []
    prev_gray = None
    idx = 0
    while len(frames) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if max_width and w > max_width:
            frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90))
        if prev_gray is None or np.mean(np.abs(gray.astype(np.float32) - prev_gray)) >= min_diff:
            frames.append((idx, frame))
            prev_gray = gray.astype(np.float32)
        idx += step
        if idx >= total:
            break
    cap.release()
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", nargs="+", default=["data/raw_videos/test.mp4"])
    ap.add_argument("--out", default="data/finetune_topdown")
    ap.add_argument("--max-frames", type=int, default=60, help="max frames per video")
    ap.add_argument("--max-width", type=int, default=1920, help="resize width before saving")
    ap.add_argument("--model", default="yolov8n.pt", help="teacher model for pre-labeling")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--no-tile", action="store_true")
    args = ap.parse_args()

    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)

    model = YOLO(args.model) if args.model else None
    all_samples = []
    for vpath in args.video:
        stem = os.path.splitext(os.path.basename(vpath))[0]
        extracted = extract_frames(vpath, max_frames=args.max_frames, max_width=args.max_width)
        print(f"Extracted {len(extracted)} diverse frames from {vpath}")
        for fidx, frame in extracted:
            labels = auto_label_frame(model, frame, conf=args.conf, tile=not args.no_tile) if model else []
            all_samples.append((f"{stem}_f{fidx:05d}", frame, labels))

    random.seed(42)
    random.shuffle(all_samples)
    n_val = max(1, int(len(all_samples) * args.val_split)) if len(all_samples) > 1 else 0

    for i, (name, frame, labels) in enumerate(all_samples):
        split = "val" if i < n_val else "train"
        img_path = os.path.join(args.out, "images", split, f"{name}.jpg")
        lbl_path = os.path.join(args.out, "labels", split, f"{name}.txt")
        cv2.imwrite(img_path, frame)
        with open(lbl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(labels))

    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("path: .\ntrain: images/train\nval: images/val\nnames:\n  0: person\n  1: vehicle\n")

    zip_path = shutil.make_archive(args.out, "zip", args.out)
    print(f"Dataset ready: {args.out} ({len(all_samples) - n_val} train, {n_val} val)")
    print(f"Zipped for Colab/Kaggle: {zip_path}")


if __name__ == "__main__":
    main()

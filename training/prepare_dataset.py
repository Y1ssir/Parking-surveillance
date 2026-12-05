"""
prepare_dataset.py - build a video-split YOLO dataset (0: person, 1: vehicle)
with strong-teacher pseudo-labeling, two-model disagreement flagging, and
a 15% random audit sample for human review.

Example (Plan B for elevated/ceiling cameras):
    python training/prepare_dataset.py ^
        --train-videos data/raw_videos/test2.mp4 data/raw_videos/test4.mp4 ^
        --test-videos data/raw_videos/test3.mp4 ^
        --model yolov8x.pt --check-model yolov8s.pt ^
        --out data/finetune_elevated
"""
import argparse
import csv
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
    return (x1 + x2) / (2.0 * w), (y1 + y2) / (2.0 * h), bw / w, bh / h


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_boxes(items, iou_thresh=0.5):
    """Greedy per-class NMS. items: list of (cls_id, conf, (x1, y1, x2, y2))."""
    if not items:
        return []
    out = []
    for cls_id in sorted({it[0] for it in items}):
        cls_items = sorted([it for it in items if it[0] == cls_id], key=lambda x: -x[1])
        kept = []
        for it in cls_items:
            if all(box_iou(it[2], k[2]) <= iou_thresh for k in kept):
                kept.append(it)
        out.extend(kept)
    return out


def predict_boxes(model, frame, conf=0.25, imgsz=1280, tile=False):
    """Run YOLO and return NMS-filtered (cls_id, conf, box_xyxy) in 2-class space."""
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
        for ox, oy in [(0, 0), (w - mw, 0), (0, h - mh), (w - mw, h - mh)]:
            run_crop(frame[oy:oy + mh, ox:ox + mw], ox, oy)
    return nms_boxes(raw)


def count_disagreements(primary, secondary, iou_thresh=0.5):
    """Count boxes present in one model's predictions but unmatched in the other."""
    if secondary is None:
        return 0
    matched_sec = set()
    unmatched_pri = 0
    for cls_p, _, box_p in primary:
        best_j, best_iou = -1, 0.0
        for j, (cls_s, _, box_s) in enumerate(secondary):
            if j in matched_sec or cls_s != cls_p:
                continue
            iou = box_iou(box_p, box_s)
            if iou > best_iou:
                best_j, best_iou = j, iou
        if best_iou >= iou_thresh:
            matched_sec.add(best_j)
        else:
            unmatched_pri += 1
    return unmatched_pri + (len(secondary) - len(matched_sec))


def extract_frames(video_path, max_frames=80, min_diff=2.0, max_width=1920):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // max(1, max_frames * 2))

    frames, prev_gray, idx = [], None, 0
    while len(frames) < max_frames and idx < total:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if max_width and w > max_width:
            frame = cv2.resize(frame, (max_width, int(h * max_width / w)))
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
        if prev_gray is None or np.mean(np.abs(gray - prev_gray)) >= min_diff:
            frames.append((idx, frame))
            prev_gray = gray
        idx += step
    cap.release()
    return frames


def draw_preview(frame, detections):
    vis = frame.copy()
    for cls_id, conf, (x1, y1, x2, y2) in detections:
        color = (255, 0, 0) if cls_id == 0 else (0, 255, 0)
        label = f"{'P' if cls_id == 0 else 'V'} {conf:.2f}"
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(vis, label, (int(x1), max(15, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-videos", nargs="+", default=["data/raw_videos/test2.mp4", "data/raw_videos/test4.mp4"])
    ap.add_argument("--val-videos", nargs="*", default=[], help="if empty, last 20%% of each train video is val")
    ap.add_argument("--test-videos", nargs="*", default=["data/raw_videos/test3.mp4"], help="held-out test videos")
    ap.add_argument("--out", default="data/finetune_elevated")
    ap.add_argument("--max-frames", type=int, default=80, help="max frames per train/val video")
    ap.add_argument("--test-frames", type=int, default=40, help="max frames per held-out test video")
    ap.add_argument("--max-width", type=int, default=1920)
    ap.add_argument("--model", default="yolov8x.pt", help="strong teacher model for pre-labeling")
    ap.add_argument("--check-model", default="", help="optional 2nd model (e.g. yolov8s.pt) for disagreement")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--tile", action="store_true", help="enable 2x2 overlapping tiles (useful for tiny objects)")
    ap.add_argument("--audit-frac", type=float, default=0.15, help="random sample fraction of agreed frames")
    args = ap.parse_args()

    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(args.out, "images", split), exist_ok=True)
        os.makedirs(os.path.join(args.out, "labels", split), exist_ok=True)
    review_dir = os.path.join(args.out, "review_preview")
    os.makedirs(review_dir, exist_ok=True)

    teacher = YOLO(args.model) if args.model else None
    checker = YOLO(args.check_model) if args.check_model else None

    video_splits = [("train", v, args.max_frames) for v in args.train_videos]
    video_splits += [("val", v, args.max_frames) for v in args.val_videos]
    video_splits += [("test", v, args.test_frames) for v in args.test_videos]

    records = []
    counts = {"train": 0, "val": 0, "test": 0}
    for split, vpath, limit in video_splits:
        stem = os.path.splitext(os.path.basename(vpath))[0]
        extracted = extract_frames(vpath, max_frames=limit, max_width=args.max_width)
        print(f"[{split}] Extracted {len(extracted)} frames from {vpath}")

        n_frames = len(extracted)
        for i, (fidx, frame) in enumerate(extracted):
            # Chronological fallback val split if no dedicated --val-videos were provided
            actual_split = split
            if split == "train" and not args.val_videos and n_frames >= 5 and i >= int(n_frames * 0.8):
                actual_split = "val"

            h, w = frame.shape[:2]
            dets = predict_boxes(teacher, frame, conf=args.conf, imgsz=args.imgsz, tile=args.tile) if teacher else []
            sec = predict_boxes(checker, frame, conf=args.conf, imgsz=args.imgsz, tile=args.tile) if checker else None

            disagreements = count_disagreements(dets, sec)
            low_conf = sum(1 for _, c, _ in dets if c < 0.45)

            labels = []
            for cls_id, _, box in dets:
                yb = clip_and_yolo(box, w, h)
                if yb:
                    labels.append(f"{cls_id} {yb[0]:.6f} {yb[1]:.6f} {yb[2]:.6f} {yb[3]:.6f}")

            name = f"{stem}_f{fidx:05d}"
            cv2.imwrite(os.path.join(args.out, "images", actual_split, f"{name}.jpg"), frame)
            with open(os.path.join(args.out, "labels", actual_split, f"{name}.txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(labels))
            counts[actual_split] += 1

            records.append({
                "name": name,
                "split": actual_split,
                "boxes": len(labels),
                "low_conf": low_conf,
                "disagreements": disagreements,
                "score": disagreements * 3 + low_conf,
                "frame": frame,
                "dets": dets,
            })

    # Flag uncertain/disagreement frames + 15% random audit sample of the rest
    random.seed(42)
    flagged = [r for r in records if r["score"] > 0 or r["split"] == "test"]
    clean = [r for r in records if r["score"] == 0 and r["split"] != "test"]
    audit_k = max(1, int(len(clean) * args.audit_frac)) if clean else 0
    audited = set(r["name"] for r in random.sample(clean, audit_k)) if audit_k else set()

    queue_path = os.path.join(args.out, "review_queue.csv")
    with open(queue_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "split", "boxes", "low_conf", "disagreements", "review_reason"])
        for r in sorted(records, key=lambda x: (-x["score"], x["name"])):
            reason = (
                "held_out_test_hand_label" if r["split"] == "test"
                else "disagreement" if r["disagreements"] > 0
                else "low_conf" if r["low_conf"] > 0
                else "random_audit" if r["name"] in audited
                else "auto_ok"
            )
            writer.writerow([r["name"], r["split"], r["boxes"], r["low_conf"], r["disagreements"], reason])
            if reason != "auto_ok":
                cv2.imwrite(os.path.join(review_dir, f"{reason}_{r['name']}.jpg"), draw_preview(r["frame"], r["dets"]))

    yaml_path = os.path.join(args.out, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n  1: vehicle\n")

    zip_path = shutil.make_archive(args.out, "zip", args.out)
    print(f"Dataset ready: {args.out} (train={counts['train']}, val={counts['val']}, test={counts['test']})")
    print(f"Review queue: {queue_path} ({len(flagged) + len(audited)}/{len(records)} flagged for review)")
    print(f"Zipped for Colab/Kaggle: {zip_path}")


if __name__ == "__main__":
    main()

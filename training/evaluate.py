"""
evaluate.py - Compare models on a held-out split and print precision, recall, mAP@50.

Score a fine-tune against the pretrained checkpoint of the same size
(yolov8n.pt against a nano fine-tune, yolov8s.pt against a small fine-tune).
Ground-truth ids are read through data.yaml names, so the 2-class parking
set (person / vehicle) and an 80-class COCO yaml both work.

Usage:
    python training/evaluate.py --data data/finetune_elevated/data.yaml ^
        --models yolov8n.pt best_elevated.onnx
"""
import argparse
import glob
import time
from pathlib import Path
import cv2
import numpy as np
import yaml
from ultralytics import YOLO

PERSON_NAMES = {"person", "pedestrian", "people"}
VEHICLE_NAMES = {"vehicle", "car", "motorcycle", "bus", "truck", "van", "tricycle", "awning-tricycle", "motor"}


def resolve_map(model):
    names = getattr(model, "names", {})
    p_ids = {cid for cid, n in names.items() if str(n).lower() in PERSON_NAMES}
    v_ids = {cid for cid, n in names.items() if str(n).lower() in VEHICLE_NAMES}
    return p_ids, v_ids


def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    union = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def kind_from_names(names):
    """Map a dataset class id to 0=person or 1=vehicle. Other classes are ignored."""
    if names is None:
        names = {0: "person", 1: "vehicle"}
    if isinstance(names, list):
        names = dict(enumerate(names))
    kind = {}
    for cid, name in names.items():
        n = str(name).lower()
        if n in PERSON_NAMES:
            kind[int(cid)] = 0
        elif n in VEHICLE_NAMES:
            kind[int(cid)] = 1
    return kind


def load_gt(img_paths, kind_map):
    gts = {}
    for ip in img_paths:
        img = cv2.imread(ip)
        h, w = img.shape[:2]
        lbl = Path(str(ip).replace("images", "labels")).with_suffix(".txt")
        boxes = []
        if lbl.exists():
            with open(lbl, "r", encoding="utf-8") as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) < 5:
                        continue
                    kind = kind_map.get(int(float(p[0])))
                    if kind is None:
                        continue
                    cx, cy, bw, bh = float(p[1]) * w, float(p[2]) * h, float(p[3]) * w, float(p[4]) * h
                    boxes.append((kind, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)))
        gts[ip] = boxes
    return gts


def compute_ap50(preds_by_cls, total_gt):
    if total_gt == 0:
        return 0.0
    preds_sorted = sorted(preds_by_cls, key=lambda x: -x[0])
    tp = np.array([p[1] for p in preds_sorted], dtype=np.float32)
    fp = 1.0 - tp
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    rec = tp_cum / total_gt
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_model(model_path, img_paths, gts, conf=0.4, imgsz=960, iou_thresh=0.5):
    model = YOLO(model_path)
    p_ids, v_ids = resolve_map(model)
    target_classes = sorted(p_ids | v_ids)

    tp_cnt = {0: 0, 1: 0}
    fp_cnt = {0: 0, 1: 0}
    gt_cnt = {0: 0, 1: 0}
    ap_preds = {0: [], 1: []}

    for ip in img_paths:
        for cid, _ in gts[ip]:
            if cid in gt_cnt:
                gt_cnt[cid] += 1

    # Warmup
    if img_paths:
        model.predict(img_paths[0], classes=target_classes, conf=0.05, imgsz=imgsz, verbose=False)

    t0 = time.time()
    for ip in img_paths:
        res = model.predict(ip, classes=target_classes, conf=0.05, imgsz=imgsz, verbose=False)[0]
        gt_used = set()
        preds = []
        for box, cls, c in zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf):
            cls = int(cls)
            cid = 0 if cls in p_ids else 1 if cls in v_ids else None
            if cid is not None:
                preds.append((cid, float(c), box.tolist()))

        preds.sort(key=lambda x: -x[1])
        for cid, cval, pbox in preds:
            best_j, best_iou = -1, 0.0
            for j, (gcid, gbox) in enumerate(gts[ip]):
                if j in gt_used or gcid != cid:
                    continue
                iou = box_iou(pbox, gbox)
                if iou > best_iou:
                    best_j, best_iou = j, iou
            is_tp = 1 if best_iou >= iou_thresh else 0
            if is_tp:
                gt_used.add(best_j)
            ap_preds[cid].append((cval, is_tp))
            if cval >= conf:
                if is_tp:
                    tp_cnt[cid] += 1
                else:
                    fp_cnt[cid] += 1
    dt = time.time() - t0
    fps = len(img_paths) / dt if dt > 0 else 0.0

    def pr(cid):
        p = tp_cnt[cid] / max(1, tp_cnt[cid] + fp_cnt[cid])
        r = tp_cnt[cid] / max(1, gt_cnt[cid])
        ap = compute_ap50(ap_preds[cid], gt_cnt[cid])
        return p, r, ap

    p_p, p_r, p_ap = pr(0)
    v_p, v_r, v_ap = pr(1)
    active = [ap for cid, ap in [(0, p_ap), (1, v_ap)] if gt_cnt[cid] > 0]
    map50 = sum(active) / max(1, len(active))
    return {
        "model": Path(model_path).name,
        "map50": map50,
        "p_p": p_p, "p_r": p_r,
        "v_p": v_p, "v_r": v_r,
        "fps": fps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data.yaml")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--models", nargs="+", default=["yolov8n.pt", "best_elevated.onnx"])
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=960)
    args = ap.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = Path(cfg.get("path", Path(args.data).parent))
    if not root.is_absolute():
        root = (Path(args.data).parent / root).resolve()
    img_dir = root / cfg[args.split]
    img_paths = sorted(glob.glob(str(img_dir / "*.jpg")) + glob.glob(str(img_dir / "*.png")))
    if not img_paths:
        raise SystemExit(f"No images found in {img_dir}")

    kind_map = kind_from_names(cfg.get("names"))
    if not kind_map:
        raise SystemExit(f"No person or vehicle names in {args.data}")
    gts = load_gt(img_paths, kind_map)
    print(f"Evaluating on {len(img_paths)} '{args.split}' images (conf={args.conf}, imgsz={args.imgsz}).")
    print("Compare a fine-tune to the pretrained model of the same size (n vs n, s vs s).\n")
    print("| Model | mAP@50 | Person P / R | Vehicle P / R | Speed (FPS) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for m in args.models:
        r = eval_model(m, img_paths, gts, conf=args.conf, imgsz=args.imgsz)
        print(f"| {r['model']} | {r['map50']:.3f} | {r['p_p']:.2f} / {r['p_r']:.2f} | "
              f"{r['v_p']:.2f} / {r['v_r']:.2f} | {r['fps']:.1f} |")


if __name__ == "__main__":
    main()

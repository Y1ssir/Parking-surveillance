"""
train.py - Fine-tune YOLOv8 for real-world parking surveillance (0: person, 1: vehicle).

Supports:
  - Elevated/ceiling camera augmentations (default: degrees=15, flipud=0, hsv_v=0.4, erasing=0.2)
  - Optional COCO128 replay mixing (--coco-replay) to prevent catastrophic forgetting
  - Optional VisDrone Stage 1 pre-finetuning (--visdrone) for steep 75-90 deg views
  - ONNX export (--export-onnx) for faster CPU inference

Usage (Colab / Kaggle GPU):
    python training/train.py --custom-data custom_dataset/data.yaml --coco-replay 80 --export-onnx
"""
import argparse
import glob
import os
import random
import shutil
from pathlib import Path
import torch
import yaml
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

COCO_MAP = {0: 0, 2: 1, 3: 1, 5: 1, 7: 1}  # person -> 0; car, motorcycle, bus, truck -> 1
VISDRONE_MAP = {0: 0, 1: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1}


def remap_label_file(src_txt, dst_txt, class_map):
    lines = []
    with open(src_txt, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if parts and int(parts[0]) in class_map:
                lines.append(f"{class_map[int(parts[0])]} " + " ".join(parts[1:]))
    with open(dst_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return len(lines)


def add_coco_replay(data_yaml_path, max_images=80):
    """Mix up to `max_images` from coco128 (remapped to 0: person, 1: vehicle) into train/."""
    if max_images <= 0:
        return data_yaml_path
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds_root = Path(cfg.get("path", Path(data_yaml_path).parent))
    if not ds_root.is_absolute():
        ds_root = (Path(data_yaml_path).parent / ds_root).resolve()

    train_img_dir = ds_root / cfg["train"]
    train_lbl_dir = Path(str(train_img_dir).replace("images", "labels"))
    coco_info = check_det_dataset("coco128.yaml")
    coco_root = Path(coco_info["path"])
    coco_imgs = sorted(glob.glob(str(coco_root / "images" / "train2017" / "*.jpg")))
    random.seed(42)
    random.shuffle(coco_imgs)

    added = 0
    for img_path in coco_imgs:
        if added >= max_images:
            break
        stem = Path(img_path).stem
        lbl_path = coco_root / "labels" / "train2017" / f"{stem}.txt"
        if not lbl_path.exists():
            continue
        dst_lbl = train_lbl_dir / f"coco_replay_{stem}.txt"
        n_boxes = remap_label_file(lbl_path, dst_lbl, COCO_MAP)
        if n_boxes == 0:
            dst_lbl.unlink(missing_ok=True)
            continue
        shutil.copy2(img_path, train_img_dir / f"coco_replay_{stem}.jpg")
        added += 1
    print(f"Added {added} COCO replay images to {train_img_dir}")
    return data_yaml_path


def prepare_visdrone_2cls():
    """Download VisDrone via Ultralytics and remap labels to 2 classes (person, vehicle)."""
    info = check_det_dataset("VisDrone.yaml")
    root = Path(info["path"])
    out_yaml = root / "VisDrone_2cls.yaml"
    marker = root / ".remapped_2cls"

    if not marker.exists():
        for split_dir in ("VisDrone2019-DET-train", "VisDrone2019-DET-val"):
            lbl_dir = root / split_dir / "labels"
            if not lbl_dir.exists():
                continue
            for txt in glob.glob(str(lbl_dir / "*.txt")):
                remap_label_file(txt, txt, VISDRONE_MAP)
        marker.touch()

    out_yaml.write_text(
        f"path: {root.as_posix()}\n"
        "train: VisDrone2019-DET-train/images\n"
        "val: VisDrone2019-DET-val/images\n"
        "names:\n  0: person\n  1: vehicle\n",
        encoding="utf-8",
    )
    return str(out_yaml)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="yolov8n.pt")
    ap.add_argument("--camera-angle", choices=["elevated", "topdown"], default="elevated")
    ap.add_argument("--visdrone", action="store_true", help="optional Stage 1 on VisDrone")
    ap.add_argument("--visdrone-epochs", type=int, default=20)
    ap.add_argument("--custom-data", required=True, help="path to custom data.yaml")
    ap.add_argument("--custom-epochs", type=int, default=50)
    ap.add_argument("--coco-replay", type=int, default=80, help="COCO replay images to mix into train")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.002)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    aug = (
        {"degrees": 15.0, "flipud": 0.0, "fliplr": 0.5, "hsv_v": 0.4, "erasing": 0.2}
        if args.camera_angle == "elevated"
        else {"degrees": 180.0, "flipud": 0.5, "fliplr": 0.5, "hsv_v": 0.4, "erasing": 0.1}
    )

    weights = args.base_model
    if args.visdrone:
        vd_yaml = prepare_visdrone_2cls()
        print("Stage 1 (optional VisDrone): Training...")
        res = YOLO(weights).train(
            data=vd_yaml, epochs=args.visdrone_epochs, imgsz=args.imgsz,
            batch=args.batch, device=args.device, project="runs/parking",
            name="stage1_visdrone", **aug,
        )
        weights = os.path.join(res.save_dir, "weights", "best.pt")

    if args.coco_replay > 0:
        add_coco_replay(args.custom_data, max_images=args.coco_replay)

    print(f"Fine-tuning {weights} on {args.custom_data} ({args.camera_angle} mode)...")
    res = YOLO(weights).train(
        data=args.custom_data,
        epochs=args.custom_epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        lr0=args.lr0,
        patience=20,
        project="runs/parking",
        name="finetuned_parking",
        **aug,
    )
    best_pt = os.path.join(res.save_dir, "weights", "best.pt")
    print(f"Final best weights: {best_pt}")

    if args.export_onnx and os.path.exists(best_pt):
        YOLO(best_pt).export(format="onnx", imgsz=args.imgsz)


if __name__ == "__main__":
    main()

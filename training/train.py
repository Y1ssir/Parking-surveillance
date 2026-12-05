"""
train.py - 2-stage YOLOv8 fine-tuning for top-down parking surveillance.

Classes:
    0: person
    1: vehicle

Stage 1 (recommended): Pre-finetune on VisDrone (drone/top-down dataset) remapped
    to 2 classes (person, vehicle) so the model learns overhead silhouettes.
Stage 2: Fine-tune on your camera-specific dataset (from prepare_dataset.py).

Usage (Colab / Kaggle / GPU machine):
    python training/train.py --custom-data data/finetune_topdown/data.yaml --visdrone
"""
import argparse
import glob
import os
from pathlib import Path
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

# VisDrone class IDs:
# 0: pedestrian, 1: people -> 0 (person)
# 3: car, 4: van, 5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor -> 1 (vehicle)
VISDRONE_MAP = {0: 0, 1: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1, 8: 1, 9: 1}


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
                lines = []
                with open(txt, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if not parts:
                            continue
                        cid = int(parts[0])
                        if cid in VISDRONE_MAP:
                            lines.append(f"{VISDRONE_MAP[cid]} " + " ".join(parts[1:]))
                with open(txt, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))
        marker.touch()

    out_yaml.write_text(
        f"path: {root.as_posix()}\n"
        "train: VisDrone2019-DET-train/images\n"
        "val: VisDrone2019-DET-val/images\n"
        "names:\n"
        "  0: person\n"
        "  1: vehicle\n",
        encoding="utf-8",
    )
    return str(out_yaml)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="yolov8n.pt")
    ap.add_argument("--visdrone", action="store_true", help="run Stage 1 on VisDrone")
    ap.add_argument("--visdrone-epochs", type=int, default=25)
    ap.add_argument("--custom-data", default=None, help="path to custom data.yaml")
    ap.add_argument("--custom-epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0", help="'0' for GPU, 'cpu' for CPU")
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    weights = args.base_model
    if args.visdrone:
        vd_yaml = prepare_visdrone_2cls()
        print("Stage 1: Training on VisDrone (2 classes)...")
        model = YOLO(weights)
        res = model.train(
            data=vd_yaml,
            epochs=args.visdrone_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            degrees=180.0,
            flipud=0.5,
            fliplr=0.5,
            project="runs/parking",
            name="stage1_visdrone",
        )
        weights = os.path.join(res.save_dir, "weights", "best.pt")

    if args.custom_data:
        print(f"Stage 2: Fine-tuning on {args.custom_data} from {weights}...")
        model = YOLO(weights)
        res = model.train(
            data=args.custom_data,
            epochs=args.custom_epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            degrees=180.0,
            flipud=0.5,
            fliplr=0.5,
            lr0=0.002,
            patience=15,
            project="runs/parking",
            name="stage2_custom",
        )
        weights = os.path.join(res.save_dir, "weights", "best.pt")

    print(f"Final best weights: {weights}")
    if args.export_onnx and os.path.exists(weights):
        YOLO(weights).export(format="onnx", imgsz=args.imgsz)


if __name__ == "__main__":
    main()

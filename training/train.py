"""
Fine-tune YOLOv8 for parking cameras while keeping the COCO detection head.

data.yaml lists all 80 COCO names, so Ultralytics keeps the pretrained
classification layers (person, car, motorcycle, bus, truck, ...). Local labels
stay 0=person / 1=vehicle on disk; this script copies them into a build
directory and remaps vehicle -> car (class 2).

One mixed run, early backbone layers frozen:
  - your train frames, repeated so they are not swamped
  - an optional VisDrone subset (capped; prefer frames that are not only specks)
  - large-object images from COCO val2017 (person or car taller than 15% of the frame)

Compare the result to the base model of the same size (yolov8n.pt vs a nano
fine-tune). The Colab notebook training/train_colab.ipynb follows this recipe
and reads the official VisDrone DET zips from Drive.

Usage (from the project root, on a GPU machine):
    python training/train.py --custom-data data/finetune_elevated/data.yaml --export-onnx
    python training/train.py --custom-data data/finetune_elevated/data.yaml --visdrone-zip VisDrone2019-DET-train.zip --export-onnx
"""
import argparse
import json
import random
import shutil
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
import yaml
from PIL import Image
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset

# Standard COCO 80 names, same order as yolov8n.pt. nc must stay 80.
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]
# Official instances_*.json category ids (the 90-id scheme, 80 of them).
COCO_CAT_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77,
    78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]
CAT_TO_YOLO = {cid: i for i, cid in enumerate(COCO_CAT_IDS)}

# Local dataset: 0 person, 1 vehicle. Vehicle becomes COCO car.
CUSTOM_TO_COCO = {0: 0, 1: 2}

# Ultralytics VisDrone.yaml class index -> COCO index.
# bicycle (2) is left out on purpose: the detector does not treat bicycles as vehicles.
# van has no COCO class and is mapped to car. Tricycle, awning-tricycle, and motor
# are mapped to motorcycle, the closest COCO vehicle the detector already uses.
UL_VD_TO_COCO = {0: 0, 1: 0, 3: 2, 4: 2, 5: 7, 6: 3, 7: 3, 8: 5, 9: 3}

# Official DET comma annotations (category field, 1-based). 0=ignored and 3=bicycle dropped.
OFFICIAL_VD_TO_COCO = {1: 0, 2: 0, 4: 2, 5: 2, 6: 7, 7: 3, 8: 3, 9: 5, 10: 3}

COCO_ANN_URL = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_URL = "https://images.cocodataset.org/val2017/{name}"


def sibling_labels(img_dir: Path) -> Path:
    parts = list(img_dir.parts)
    try:
        i = parts.index("images")
    except ValueError as exc:
        raise SystemExit(f"Expected an images/ folder, got {img_dir}") from exc
    parts[i] = "labels"
    return Path(*parts)


def list_images(folder: Path):
    # One pattern per type. On Windows, *.jpg already matches *.JPG.
    found = {}
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for path in folder.glob(ext):
            found[str(path.resolve()).lower()] = path
    return sorted(found.values(), key=lambda p: p.name.lower())


def remap_yolo_lines(text, class_map):
    out = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cid = int(float(parts[0]))
        if cid not in class_map:
            continue
        out.append(f"{class_map[cid]} " + " ".join(parts[1:]))
    return out


def write_coco_yaml(root: Path, include_test: bool) -> Path:
    lines = [
        f"path: {root.as_posix()}",
        "train: images/train",
        "val: images/val",
    ]
    if include_test:
        lines.append("test: images/test")
    lines.append("names:")
    lines.extend(f"  {i}: {name}" for i, name in enumerate(COCO_NAMES))
    path = root / "data.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def add_image(out: Path, split: str, stem: str, src: Path, lines):
    img_dir = out / "images" / split
    lbl_dir = out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, img_dir / f"{stem}{src.suffix.lower()}")
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")


def copy_custom(data_yaml, out: Path, repeat: int):
    with open(data_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds_root = Path(cfg.get("path") or Path(data_yaml).parent)
    if not ds_root.is_absolute():
        ds_root = (Path(data_yaml).parent / ds_root).resolve()

    counts = Counter()
    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        img_dir = ds_root / rel
        if not img_dir.is_dir():
            continue
        lbl_dir = sibling_labels(img_dir)
        nrep = repeat if split == "train" else 1
        for img in list_images(img_dir):
            lbl = lbl_dir / f"{img.stem}.txt"
            text = lbl.read_text(encoding="utf-8") if lbl.exists() else ""
            lines = remap_yolo_lines(text, CUSTOM_TO_COCO)
            for r in range(nrep):
                stem = img.stem if r == 0 else f"{img.stem}_rep{r}"
                add_image(out, split, stem, img, lines)
                counts[split] += 1
    if counts["val"] == 0:
        raise SystemExit(f"No val images found from {data_yaml}")
    return counts


def max_box_height(lines):
    heights = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 5:
            heights.append(float(parts[4]))
    return max(heights) if heights else 0.0


def copy_visdrone_zip(out: Path, zip_path: str, max_images: int, seed: int, min_box_frac: float):
    """Official VisDrone DET zip: images/ plus comma-separated annotations/."""
    raw = out.parent / "_visdrone_raw"
    shutil.rmtree(raw, ignore_errors=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw)
    img_dir = next(p for p in raw.rglob("images") if p.is_dir())
    ann_dir = next(p for p in raw.rglob("annotations") if p.is_dir())
    imgs = list_images(img_dir)
    random.seed(seed)
    random.shuffle(imgs)
    labeled = []
    for img in imgs:
        ann = ann_dir / f"{img.stem}.txt"
        if not ann.exists():
            continue
        with Image.open(img) as im:
            width, height = im.size
        lines = official_vd_lines(ann.read_text(encoding="utf-8"), width, height)
        if lines:
            labeled.append((img, lines))
    kept = _add_visdrone(out, labeled, max_images, min_box_frac)
    shutil.rmtree(raw, ignore_errors=True)
    print(f"VisDrone subset: {kept} train images from {zip_path} (cap {max_images})")
    return kept


def copy_visdrone_ultra(out: Path, max_images: int, seed: int, min_box_frac: float):
    """Copy a subset of the Ultralytics VisDrone conversion. Does not edit the source labels."""
    info = check_det_dataset("VisDrone.yaml")
    root = Path(info["path"])
    train_rel = info["train"]
    img_dir = Path(train_rel) if Path(train_rel).is_absolute() else root / train_rel
    lbl_dir = sibling_labels(img_dir)
    imgs = list_images(img_dir)
    random.seed(seed)
    random.shuffle(imgs)
    labeled = []
    for img in imgs:
        lbl = lbl_dir / f"{img.stem}.txt"
        if not lbl.exists():
            continue
        lines = remap_yolo_lines(lbl.read_text(encoding="utf-8"), UL_VD_TO_COCO)
        if lines:
            labeled.append((img, lines))
    kept = _add_visdrone(out, labeled, max_images, min_box_frac)
    print(f"VisDrone subset: {kept} train images (cap {max_images})")
    return kept


def _add_visdrone(out: Path, labeled, max_images: int, min_box_frac: float):
    """Prefer frames with at least one reasonably tall box, then fill the cap."""
    preferred = [(img, lines) for img, lines in labeled if max_box_height(lines) >= min_box_frac]
    rest = [(img, lines) for img, lines in labeled if max_box_height(lines) < min_box_frac]
    kept = 0
    for img, lines in preferred + rest:
        if kept >= max_images:
            break
        add_image(out, "train", f"vd_{img.stem}", img, lines)
        kept += 1
    return kept


def official_vd_lines(ann_text, width, height):
    lines = []
    for row in ann_text.splitlines():
        parts = [p for p in row.strip().split(",") if p != ""]
        if len(parts) < 6:
            continue
        x, y, bw, bh = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
        cat = int(float(parts[5]))
        if cat not in OFFICIAL_VD_TO_COCO or bw <= 0 or bh <= 0 or width <= 0 or height <= 0:
            continue
        cx = (x + bw / 2) / width
        cy = (y + bh / 2) / height
        nw, nh = bw / width, bh / height
        if not (0 < cx < 1 and 0 < cy < 1 and nw > 0 and nh > 0):
            continue
        lines.append(
            f"{OFFICIAL_VD_TO_COCO[cat]} {cx:.6f} {cy:.6f} {min(nw, 1):.6f} {min(nh, 1):.6f}"
        )
    return lines


def _download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, dest)


def _coco_lines(img, anns):
    w, h = img["width"], img["height"]
    lines = []
    for ann in anns:
        cid = CAT_TO_YOLO.get(ann["category_id"])
        if cid is None:
            continue
        x, y, bw, bh = ann["bbox"]
        if bw <= 1 or bh <= 1 or w <= 0 or h <= 0:
            continue
        cx = (x + bw / 2) / w
        cy = (y + bh / 2) / h
        nw, nh = bw / w, bh / h
        if not (0 < cx < 1 and 0 < cy < 1 and nw > 0 and nh > 0):
            continue
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {min(nw, 1):.6f} {min(nh, 1):.6f}")
    return lines


def _balanced_coco(person_imgs, car_imgs, n, rng):
    """Alternate person-heavy and car-heavy images so people are not crowded out."""
    rng.shuffle(person_imgs)
    rng.shuffle(car_imgs)
    picked, seen = [], set()
    i = j = 0
    while len(picked) < n and (i < len(person_imgs) or j < len(car_imgs)):
        for pool, idx in ((person_imgs, i), (car_imgs, j)):
            if len(picked) >= n:
                break
            while idx < len(pool):
                img = pool[idx]
                idx += 1
                if img["id"] not in seen:
                    seen.add(img["id"])
                    picked.append(img)
                    break
            if pool is person_imgs:
                i = idx
            else:
                j = idx
    return picked, seen


def coco_replay(out: Path, max_train: int, min_frac: float, seed: int, cache: Path, max_val: int):
    """Tall person/car images from COCO val2017. Every COCO box on those images is kept."""
    if max_train <= 0 and max_val <= 0:
        return 0, 0
    cache.mkdir(parents=True, exist_ok=True)
    ann_json = cache / "annotations" / "instances_val2017.json"
    if not ann_json.exists():
        zip_path = cache / "annotations_trainval2017.zip"
        _download(COCO_ANN_URL, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extract("annotations/instances_val2017.json", cache)

    with open(ann_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    by_image = {}
    for ann in data["annotations"]:
        if ann.get("iscrowd"):
            continue
        by_image.setdefault(ann["image_id"], []).append(ann)

    person_imgs, car_imgs = [], []
    for img in data["images"]:
        h = img["height"] or 1
        anns = by_image.get(img["id"], [])
        if any(a["category_id"] == 1 and (a["bbox"][3] / h) >= min_frac for a in anns):
            person_imgs.append(img)
        if any(a["category_id"] == 3 and (a["bbox"][3] / h) >= min_frac for a in anns):
            car_imgs.append(img)

    rng = random.Random(seed)
    train_picked, seen = _balanced_coco(person_imgs, car_imgs, max_train, rng)
    remain_p = [img for img in person_imgs if img["id"] not in seen]
    remain_c = [img for img in car_imgs if img["id"] not in seen]
    val_picked, _ = _balanced_coco(remain_p, remain_c, max_val, rng)

    img_cache = cache / "val2017"
    added_train = added_val = 0
    jobs = [("train", train_picked), ("val", val_picked)]
    for split, picked in jobs:
        for img in picked:
            name = img["file_name"]
            src = img_cache / name
            try:
                _download(COCO_IMG_URL.format(name=name), src)
            except Exception as exc:
                print(f"Skip {name}: {exc}")
                continue
            lines = _coco_lines(img, by_image.get(img["id"], []))
            if not lines:
                continue
            add_image(out, split, f"coco_{Path(name).stem}", src, lines)
            if split == "train":
                added_train += 1
                if added_train % 50 == 0:
                    print(f"  COCO train replay {added_train}/{len(train_picked)}")
            else:
                added_val += 1
    print(
        f"COCO replay: {added_train} train + {added_val} val images "
        f"with a person or car taller than {min_frac:.0%} of the frame"
    )
    if max_train and added_train < min(50, max_train):
        raise SystemExit(f"Only gathered {added_train} COCO train images; check the download.")
    return added_train, added_val


def box_histogram(out: Path, split="train"):
    counts = Counter()
    lbl_dir = out / "labels" / split
    n_img = len(list_images(out / "images" / split)) if (out / "images" / split).is_dir() else 0
    if lbl_dir.is_dir():
        for txt in lbl_dir.glob("*.txt"):
            for line in txt.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if parts:
                    counts[int(float(parts[0]))] += 1
    print(f"{split}: {n_img} images, box counts by COCO id: {counts.most_common(8)}")
    return counts


def build_dataset(args):
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    counts = copy_custom(args.custom_data, out, args.repeat)
    print(
        f"Parking frames copied (train repeated x{args.repeat}): "
        f"train={counts['train']} val={counts['val']} test={counts['test']}"
    )
    if args.visdrone_zip:
        copy_visdrone_zip(out, args.visdrone_zip, args.visdrone_max, args.seed, args.visdrone_min_box)
    elif args.visdrone:
        copy_visdrone_ultra(out, args.visdrone_max, args.seed, args.visdrone_min_box)
    coco_replay(
        out, args.coco_replay, args.min_box_frac, args.seed, Path(args.coco_cache), args.coco_val
    )
    hist = box_histogram(out, "train")
    box_histogram(out, "val")
    if hist[0] == 0 or hist[2] == 0:
        raise SystemExit("Train set has no person (0) or car (2) boxes. The COCO head would not see your classes.")
    include_test = (out / "images" / "test").is_dir() and bool(list_images(out / "images" / "test"))
    yaml_path = write_coco_yaml(out, include_test)
    # Fail loudly if a future edit drops back to 2 names and replaces the head.
    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    n = len(loaded["names"])
    if n != 80:
        raise SystemExit(f"data.yaml has {n} names; expected 80 so the COCO head is kept.")
    print(f"Mixed dataset: {yaml_path} (80 COCO names)")
    return str(yaml_path)


def main():
    ap = argparse.ArgumentParser(description="Fine-tune YOLOv8 without replacing the COCO head.")
    ap.add_argument("--base-model", default="yolov8n.pt")
    ap.add_argument("--camera-angle", choices=["elevated", "topdown"], default="elevated")
    ap.add_argument("--custom-data", required=True, help="path to the 2-class parking data.yaml")
    ap.add_argument("--repeat", type=int, default=10, help="copies of each parking train image")
    ap.add_argument("--visdrone-zip", default="", help="official VisDrone2019-DET-train zip")
    ap.add_argument("--visdrone", action="store_true", help="mix a VisDrone subset via the Ultralytics download")
    ap.add_argument("--visdrone-max", type=int, default=400)
    ap.add_argument("--visdrone-min-box", type=float, default=0.03, help="prefer VisDrone boxes at least this tall")
    ap.add_argument("--coco-replay", type=int, default=500, help="large-object COCO val2017 train images")
    ap.add_argument("--coco-val", type=int, default=80, help="large-object COCO images added to val")
    ap.add_argument("--min-box-frac", type=float, default=0.15)
    ap.add_argument("--coco-cache", default="runs/parking/coco_cache")
    ap.add_argument("--out", default="runs/parking/mixed_elevated")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--freeze", type=int, default=10, help="freeze the first N layers")
    ap.add_argument("--lr0", type=float, default=0.0005)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--export-onnx", action="store_true")
    args = ap.parse_args()

    # Small rotation: YOLO stores the axis-aligned box around a rotated label,
    # so a large `degrees` loosens every box. Fixed oblique cameras stay near 0-5.
    if args.camera_angle == "elevated":
        aug = {
            "degrees": 3.0, "flipud": 0.0, "fliplr": 0.5, "hsv_v": 0.4, "erasing": 0.2,
            "mosaic": 0.5, "mixup": 0.0, "scale": 0.4, "close_mosaic": 15,
        }
    else:
        aug = {
            "degrees": 5.0, "flipud": 0.5, "fliplr": 0.5, "hsv_v": 0.4, "erasing": 0.1,
            "mosaic": 0.8, "mixup": 0.0, "scale": 0.5, "close_mosaic": 10,
        }

    data_yaml = build_dataset(args)
    print(f"Training {args.base_model} for {args.epochs} epochs, freeze={args.freeze}, AdamW lr0={args.lr0}")
    res = YOLO(args.base_model).train(
        data=data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        freeze=args.freeze,
        optimizer="AdamW",
        lr0=args.lr0,
        patience=15,
        seed=args.seed,
        project="runs/parking",
        name="finetuned_parking",
        **aug,
    )
    best_pt = Path(res.save_dir) / "weights" / "best.pt"
    last_pt = Path(res.save_dir) / "weights" / "last.pt"
    print(f"best.pt (chosen on the parking val split, which is small): {best_pt}")
    print(f"last.pt (also compare this on a held-out clip): {last_pt}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    root = Path.cwd()
    shutil.copy2(best_pt, root / f"best_elevated_{stamp}.pt")
    shutil.copy2(best_pt, root / "best_elevated.pt")
    if last_pt.exists():
        shutil.copy2(last_pt, root / f"last_elevated_{stamp}.pt")
    if args.export_onnx:
        onnx_path = Path(YOLO(str(best_pt)).export(format="onnx", imgsz=args.imgsz))
        shutil.copy2(onnx_path, root / f"best_elevated_{stamp}.onnx")
        shutil.copy2(onnx_path, root / "best_elevated.onnx")
        print(f"ONNX: {root / f'best_elevated_{stamp}.onnx'}")
    print("Fair check: training/evaluate.py with this file and the base model of the same size.")


if __name__ == "__main__":
    main()

"""One-shot writer for train_colab.ipynb. Not part of the training recipe."""
import json
from pathlib import Path

def src(text):
    lines = text.strip("\n").split("\n")
    return [ln + "\n" for ln in lines]

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": src(text)}

def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src(text),
    }

cells = []

cells.append(md("""
# Parking Surveillance — mixed fine-tune (Google Drive + Colab GPU)

One training run on `yolov8n.pt`. The dataset yaml lists all **80 COCO names**, so Ultralytics keeps the pretrained detection head (the layers that already know person and car). Local labels stay `0: person`, `1: vehicle` inside `finetune_elevated.zip`; this notebook copies them and remaps vehicle to COCO car (`2`).

**Drive files used**
- `VisDrone2019-DET-train.zip` — official DET layout (`images/` and comma-separated `annotations/`). A **subset** is mixed in. The val zip is not used.
- `finetune_elevated.zip` — cleaned elevated-camera frames. Each train image is copied several times so those frames are not swamped.

**What is mixed into train**
- About 400 VisDrone images, preferring frames that are not only tiny specks.
- Your train frames, repeated 10 times.
- About 500 COCO val2017 images, balanced between a tall person and a tall car (box height ≥ 15% of the frame). Every COCO box on those images is kept.

**Val** is your parking val split plus about 80 held-out COCO large-object images, so `best.pt` cannot be chosen only on 20 near-duplicate parking frames.

**Label decisions (VisDrone)**
- Pedestrian and people → person (`0`). Car and van → car (`2`). Truck → truck (`7`). Bus → bus (`5`).
- Tricycle, awning-tricycle, and motor → motorcycle (`3`).
- Bicycle boxes, and VisDrone category 0 (ignored regions), are left out.

**Train settings:** `freeze=10`, `optimizer=AdamW`, `lr0=0.0005`, `degrees=3`, milder mosaic/scale so close cars do not shrink into drone-sized boxes.

Weights are saved with a date suffix, and also as `best_elevated.pt` / `best_elevated.onnx` so `src/main.py` still finds them. The fair baseline for this nano run is `yolov8n.pt`.
"""))

cells.append(code("""
!pip install -q ultralytics pyyaml pillow
import torch
print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
"""))

cells.append(code("""
# Mount Google Drive and set the folder where your .zip files live
import os
from google.colab import drive
drive.mount('/content/drive')

# EDIT THIS if your zips are in a subfolder (e.g. '/content/drive/MyDrive/Parking_surveillance')
DRIVE_DIR = '/content/drive/MyDrive'
def find_zip(*names):
    for n in names:
        p = os.path.join(DRIVE_DIR, n)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f'None of {names} found in {DRIVE_DIR}')

VD_TRAIN_ZIP = find_zip('Copie de VisDrone2019-DET-train.zip', 'VisDrone2019-DET-train.zip')
CUSTOM_ZIP = find_zip('finetune_elevated.zip')
print('Found:', VD_TRAIN_ZIP, CUSTOM_ZIP)
"""))

cells.append(code(r'''
# One mixed dataset, 80 COCO names. Same mapping as training/train.py.
import json, random, shutil, urllib.request, zipfile
from collections import Counter
from pathlib import Path
from PIL import Image

VISDRONE_MAX = 400
VISDRONE_MIN_BOX = 0.03
CUSTOM_REPEAT = 10
REPLAY_MAX = 500
COCO_VAL = 80
MIN_BOX_FRAC = 0.15
SEED = 42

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
COCO_CAT_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51,
    52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77,
    78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]
CAT_TO_YOLO = {cid: i for i, cid in enumerate(COCO_CAT_IDS)}
CUSTOM_TO_COCO = {0: 0, 1: 2}  # vehicle -> car
# 0 ignored and 3 bicycle are omitted. 5 van -> car. 7/8/10 -> motorcycle.
OFFICIAL_VD_TO_COCO = {1: 0, 2: 0, 4: 2, 5: 2, 6: 7, 7: 3, 8: 3, 9: 5, 10: 3}
assert len(COCO_NAMES) == 80 and len(COCO_CAT_IDS) == 80

mixed = Path("/content/mixed_elevated")
shutil.rmtree(mixed, ignore_errors=True)

def add_image(split, stem, src, lines):
    img_dir = mixed / "images" / split
    lbl_dir = mixed / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, img_dir / f"{stem}{Path(src).suffix.lower()}")
    (lbl_dir / f"{stem}.txt").write_text("\n".join(lines))

def remap_yolo(text, class_map):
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
        cx, cy = (x + bw / 2) / width, (y + bh / 2) / height
        nw, nh = bw / width, bh / height
        if not (0 < cx < 1 and 0 < cy < 1 and nw > 0 and nh > 0):
            continue
        lines.append(f"{OFFICIAL_VD_TO_COCO[cat]} {cx:.6f} {cy:.6f} {min(nw, 1):.6f} {min(nh, 1):.6f}")
    return lines

def max_box_height(lines):
    heights = [float(line.split()[4]) for line in lines if len(line.split()) >= 5]
    return max(heights) if heights else 0.0

def list_imgs(folder):
    return sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.jpeg")) + sorted(folder.glob("*.png"))

def coco_lines(img, anns):
    w, h = img["width"], img["height"]
    lines = []
    for ann in anns:
        cid = CAT_TO_YOLO.get(ann["category_id"])
        if cid is None:
            continue
        x, y, bw, bh = ann["bbox"]
        if bw <= 1 or bh <= 1 or w <= 0 or h <= 0:
            continue
        cx, cy, nw, nh = (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h
        if not (0 < cx < 1 and 0 < cy < 1 and nw > 0 and nh > 0):
            continue
        lines.append(f"{cid} {cx:.6f} {cy:.6f} {min(nw, 1):.6f} {min(nh, 1):.6f}")
    return lines

def balanced_coco(person_imgs, car_imgs, n, rng):
    rng.shuffle(person_imgs)
    rng.shuffle(car_imgs)
    picked, seen = [], set()
    i = j = 0
    while len(picked) < n and (i < len(person_imgs) or j < len(car_imgs)):
        for which in ("p", "c"):
            if len(picked) >= n:
                break
            pool = person_imgs if which == "p" else car_imgs
            idx = i if which == "p" else j
            while idx < len(pool):
                img = pool[idx]
                idx += 1
                if img["id"] not in seen:
                    seen.add(img["id"])
                    picked.append(img)
                    break
            if which == "p":
                i = idx
            else:
                j = idx
    return picked, seen

# --- parking frames (train repeated) ---
custom_raw = Path("/content/custom_raw")
shutil.rmtree(custom_raw, ignore_errors=True)
with zipfile.ZipFile(CUSTOM_ZIP) as zf:
    zf.extractall(custom_raw)
if (custom_raw / "images" / "train").is_dir():
    custom_root = custom_raw
else:
    custom_root = next(p.parent.parent for p in custom_raw.rglob("train") if p.is_dir() and p.parent.name == "images")

park_counts = Counter()
for split in ("train", "val", "test"):
    img_dir = custom_root / "images" / split
    if not img_dir.is_dir():
        continue
    lbl_dir = custom_root / "labels" / split
    nrep = CUSTOM_REPEAT if split == "train" else 1
    for img in list_imgs(img_dir):
        lbl = lbl_dir / f"{img.stem}.txt"
        text = lbl.read_text() if lbl.exists() else ""
        lines = remap_yolo(text, CUSTOM_TO_COCO)
        for r in range(nrep):
            stem = img.stem if r == 0 else f"{img.stem}_rep{r}"
            add_image(split, stem, img, lines)
            park_counts[split] += 1
if park_counts["val"] == 0:
    raise SystemExit("No parking val images in finetune_elevated.zip")
print(f"Parking copies: train={park_counts['train']} val={park_counts['val']} test={park_counts['test']}")

# --- VisDrone subset (prefer frames with a box taller than VISDRONE_MIN_BOX) ---
raw_vd = Path("/content/visdrone_raw")
shutil.rmtree(raw_vd, ignore_errors=True)
with zipfile.ZipFile(VD_TRAIN_ZIP) as zf:
    zf.extractall(raw_vd)
vd_img = next(p for p in raw_vd.rglob("images") if p.is_dir())
vd_ann = next(p for p in raw_vd.rglob("annotations") if p.is_dir())
vd_imgs = list_imgs(vd_img)
random.seed(SEED)
random.shuffle(vd_imgs)
labeled = []
for img in vd_imgs:
    ann = vd_ann / f"{img.stem}.txt"
    if not ann.exists():
        continue
    with Image.open(img) as im:
        w, h = im.size
    lines = official_vd_lines(ann.read_text(), w, h)
    if lines:
        labeled.append((img, lines))
preferred = [(img, lines) for img, lines in labeled if max_box_height(lines) >= VISDRONE_MIN_BOX]
rest = [(img, lines) for img, lines in labeled if max_box_height(lines) < VISDRONE_MIN_BOX]
vd_kept = 0
for img, lines in preferred + rest:
    if vd_kept >= VISDRONE_MAX:
        break
    add_image("train", f"vd_{img.stem}", img, lines)
    vd_kept += 1
shutil.rmtree(raw_vd, ignore_errors=True)
print(f"VisDrone subset: {vd_kept} images ({len(preferred)} with a box >= {VISDRONE_MIN_BOX:.0%})")

# --- COCO val2017 replay: balanced tall person / tall car ---
cache = Path("/content/coco_cache")
cache.mkdir(parents=True, exist_ok=True)
ann_json = cache / "annotations" / "instances_val2017.json"
if not ann_json.exists():
    zip_path = cache / "annotations_trainval2017.zip"
    url = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    print("Downloading", url)
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract("annotations/instances_val2017.json", cache)
with open(ann_json, encoding="utf-8") as f:
    coco = json.load(f)
by_image = {}
for ann in coco["annotations"]:
    if ann.get("iscrowd"):
        continue
    by_image.setdefault(ann["image_id"], []).append(ann)
person_imgs, car_imgs = [], []
for img in coco["images"]:
    h = img["height"] or 1
    anns = by_image.get(img["id"], [])
    if any(a["category_id"] == 1 and a["bbox"][3] / h >= MIN_BOX_FRAC for a in anns):
        person_imgs.append(img)
    if any(a["category_id"] == 3 and a["bbox"][3] / h >= MIN_BOX_FRAC for a in anns):
        car_imgs.append(img)
rng = random.Random(SEED)
train_picked, seen = balanced_coco(list(person_imgs), list(car_imgs), REPLAY_MAX, rng)
remain_p = [img for img in person_imgs if img["id"] not in seen]
remain_c = [img for img in car_imgs if img["id"] not in seen]
val_picked, _ = balanced_coco(remain_p, remain_c, COCO_VAL, rng)

img_cache = Path("/content/coco_cache/val2017")
img_cache.mkdir(parents=True, exist_ok=True)
replay = coco_val_n = 0
for split, picked in (("train", train_picked), ("val", val_picked)):
    for img in picked:
        name = img["file_name"]
        src = img_cache / name
        if not src.exists() or src.stat().st_size == 0:
            try:
                urllib.request.urlretrieve(f"https://images.cocodataset.org/val2017/{name}", src)
            except Exception as exc:
                print("Skip", name, exc)
                continue
        lines = coco_lines(img, by_image.get(img["id"], []))
        if not lines:
            continue
        add_image(split, f"coco_{Path(name).stem}", src, lines)
        if split == "train":
            replay += 1
            if replay % 50 == 0:
                print(f"  COCO train replay {replay}")
        else:
            coco_val_n += 1
print(f"COCO replay: {replay} train + {coco_val_n} val images")
if replay < 50:
    raise SystemExit(f"Only gathered {replay} COCO replay images")

def histogram(split):
    counts = Counter()
    lbl_dir = mixed / "labels" / split
    if lbl_dir.is_dir():
        for txt in lbl_dir.glob("*.txt"):
            for line in txt.read_text().splitlines():
                parts = line.split()
                if parts:
                    counts[int(float(parts[0]))] += 1
    n = len(list((mixed / "images" / split).glob("*.*"))) if (mixed / "images" / split).is_dir() else 0
    print(f"{split}: {n} images, top class ids {counts.most_common(8)}")
    return counts

hist = histogram("train")
histogram("val")
if hist[0] == 0 or hist[2] == 0:
    raise SystemExit("Train set has no person (0) or car (2) boxes")

names = "\n".join(f"  {i}: {n}" for i, n in enumerate(COCO_NAMES))
test_line = "test: images/test\n" if (mixed / "images" / "test").is_dir() else ""
mixed_yaml = mixed / "data.yaml"
mixed_yaml.write_text(
    f"path: {mixed}\ntrain: images/train\nval: images/val\n{test_line}names:\n{names}\n"
)
n_names = len(COCO_NAMES)
if n_names != 80:
    raise SystemExit(f"data.yaml would have {n_names} names; expected 80 so the COCO head is kept")
print("Dataset ready:", mixed_yaml, "names:", n_names)
'''))

cells.append(code("""
# Single run. freeze=10 keeps the early backbone; AdamW actually uses lr0
# (optimizer='auto' would ignore it on a short run).
from ultralytics import YOLO

BASE_MODEL = 'yolov8n.pt'  # compare later against this same file, not yolov8s.pt
EPOCHS = 40
IMGSZ = 960
BATCH = 16  # set to 8 if the T4 runs out of memory
FREEZE = 10
LR0 = 0.0005

run = YOLO(BASE_MODEL).train(
    data=str(mixed_yaml),
    epochs=EPOCHS,
    imgsz=IMGSZ,
    batch=BATCH,
    freeze=FREEZE,
    optimizer='AdamW',
    lr0=LR0,
    degrees=3.0,
    flipud=0.0,
    fliplr=0.5,
    hsv_v=0.4,
    erasing=0.2,
    mosaic=0.5,
    mixup=0.0,
    scale=0.4,
    close_mosaic=15,
    patience=15,
    seed=42,
    project='runs/parking',
    name='mixed_elevated',
)
best_pt = os.path.join(run.save_dir, 'weights', 'best.pt')
last_pt = os.path.join(run.save_dir, 'weights', 'last.pt')
print('best (picked on parking val + a little COCO):', best_pt)
print('last (compare this too on a held-out clip):', last_pt)
"""))

cells.append(code("""
# Dated copies keep history. best_elevated.* is what src/main.py loads.
from datetime import datetime
stamp = datetime.now().strftime('%Y%m%d_%H%M')
onnx_path = YOLO(best_pt).export(format='onnx', imgsz=IMGSZ)

def save_copy(src, stem):
    dst = os.path.join(DRIVE_DIR, stem)
    shutil.copy2(src, dst)
    print('Saved', dst)

save_copy(best_pt, f'best_elevated_{stamp}.pt')
save_copy(onnx_path, f'best_elevated_{stamp}.onnx')
save_copy(best_pt, 'best_elevated.pt')
save_copy(onnx_path, 'best_elevated.onnx')
if os.path.exists(last_pt):
    save_copy(last_pt, f'last_elevated_{stamp}.pt')

from google.colab import files
files.download(os.path.join(DRIVE_DIR, f'best_elevated_{stamp}.onnx'))
files.download(os.path.join(DRIVE_DIR, f'best_elevated_{stamp}.pt'))
"""))

cells.append(md("""
## After Colab

Put `best_elevated.onnx` in the project root (the browser download, or copy it from Drive). `src/main.py` loads that file first.

Score it against the **nano** baseline on the held-out parking split:

```
python training/evaluate.py --data data/finetune_elevated/data.yaml --models yolov8n.pt best_elevated.onnx
```

Then run a clip that actually has close cars and people (for example `test2.mp4` or `test4.mp4`):

```
python src/main.py data/raw_videos/test2.mp4
```

`yolov8s.pt` is a larger model. Use it as the baseline only when the fine-tune was started from `yolov8s.pt`. Also try `last_elevated_<date>.pt` if `best.pt` still looks overfit.
"""))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}
out = Path(__file__).with_name("train_colab.ipynb")
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out, "cells", len(cells))

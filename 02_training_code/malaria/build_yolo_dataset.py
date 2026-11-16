import random
import shutil
from pathlib import Path
from collections import Counter

# ---------- CONFIG ----------
CELL_IMAGES_DIR = Path(r"D:\FYP_Documents\Project\cell_images")
OUTPUT_DIR      = Path(r"D:\FYP_Documents\Project\malaria_dataset")

# Folder names inside cell_images
CLASS_FOLDERS = {
    "Parasitized": 0,
    "Uninfected":  1,
}

TRAIN_RATIO = 0.8      # 80% train, 20% val
RANDOM_SEED = 42
IMG_EXTS    = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# ----------------------------

random.seed(RANDOM_SEED)

# 1. Create output structure
for split in ["train", "val"]:
    (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

# 2. Collect all images per class
all_items = []   # list of (src_path, class_id)
for folder_name, class_id in CLASS_FOLDERS.items():
    class_dir = CELL_IMAGES_DIR / folder_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Missing folder: {class_dir}")

    images = [p for p in class_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    print(f"{folder_name}: {len(images)} images (class {class_id})")
    all_items.extend((p, class_id) for p in images)

print(f"Total images: {len(all_items)}")

# 3. Shuffle + split
random.shuffle(all_items)
split_idx = int(len(all_items) * TRAIN_RATIO)
train_items = all_items[:split_idx]
val_items   = all_items[split_idx:]

print(f"Train: {len(train_items)}  |  Val: {len(val_items)}")

# 4. Copy images + write label files
def process(items, split):
    counts = Counter()
    for src, class_id in items:
        dst_img = OUTPUT_DIR / "images" / split / src.name
        shutil.copy2(src, dst_img)

        # Full-image bounding box label
        dst_lbl = OUTPUT_DIR / "labels" / split / f"{src.stem}.txt"
        dst_lbl.write_text(f"{class_id} 0.5 0.5 1.0 1.0\n")

        counts[class_id] += 1
    return counts

train_counts = process(train_items, "train")
val_counts   = process(val_items,   "val")

print(f"Train class distribution: {dict(train_counts)}")
print(f"Val   class distribution: {dict(val_counts)}")

# 5. Write data.yaml
yaml_path = OUTPUT_DIR / "data.yaml"
yaml_path.write_text(
    f"path: {OUTPUT_DIR.as_posix()}\n"
    f"train: images/train\n"
    f"val: images/val\n"
    f"nc: 2\n"
    f"names: ['Parasitized', 'Uninfected']\n"
)

print(f"\nDataset built at: {OUTPUT_DIR}")
print(f"data.yaml written at: {yaml_path}")
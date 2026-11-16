import random
import shutil
from pathlib import Path
from collections import Counter

# ---------- CONFIG ----------
CELL_IMAGES_DIR = Path(r"D:\FYP_Documents\Project\cell_images")
OUTPUT_DIR      = Path(r"D:\FYP_Documents\Project\malaria_mobilenet")

CLASS_FOLDERS = {"Parasitized": "Parasitized", "Uninfected": "Uninfected"}
TRAIN_RATIO   = 0.8
RANDOM_SEED   = 42
IMG_EXTS      = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# ----------------------------

random.seed(RANDOM_SEED)

# 1. Create output structure
for split in ["train", "val"]:
    for cls in CLASS_FOLDERS.values():
        (OUTPUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

# 2. Collect images per class
all_items = []
for src_name, dst_name in CLASS_FOLDERS.items():
    class_dir = CELL_IMAGES_DIR / src_name
    if not class_dir.exists():
        raise FileNotFoundError(f"Missing: {class_dir}")
    imgs = [p for p in class_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    print(f"{src_name}: {len(imgs)} images")
    all_items.extend((p, dst_name) for p in imgs)

print(f"Total: {len(all_items)}")

# 3. Shuffle + split
random.shuffle(all_items)
idx = int(len(all_items) * TRAIN_RATIO)
train_items, val_items = all_items[:idx], all_items[idx:]

# 4. Copy with class prefix (avoids filename collisions)
def process(items, split):
    counts = Counter()
    for src, cls in items:
        new_name = f"{cls}_{src.name}"
        shutil.copy2(src, OUTPUT_DIR / split / cls / new_name)
        counts[cls] += 1
    return counts

print("Train:", dict(process(train_items, "train")))
print("Val:  ", dict(process(val_items,   "val")))

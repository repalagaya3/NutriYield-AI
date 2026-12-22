import hashlib
import random
import shutil
from pathlib import Path
from PIL import Image, ImageOps

# Configuration
SEED = 42
RAW_DIR = Path("datasets/groundnut_grades/Groundnut Dataset of Three Grades")
OUT_DIR = Path("datasets/processed")
CLASSES = ["Grade1", "Grade2", "Grade3"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Clean existing processed directory if re-running
if OUT_DIR.exists():
    shutil.rmtree(OUT_DIR)

for split in ["train", "val", "test"]:
    for grade in CLASSES:
        (OUT_DIR / split / grade).mkdir(parents=True, exist_ok=True)

seen_hashes = set()
random.seed(SEED)

print("\n=== DAY 6: PREPARING CLEAN TRAIN / VAL / TEST SPLIT ===")

for grade in CLASSES:
    grade_folder = RAW_DIR / grade
    unique_images = []

    for img_path in sorted(grade_folder.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue

        file_hash = hashlib.md5(img_path.read_bytes()).hexdigest()
        if file_hash in seen_hashes:
            continue  # Skip exact duplicates (e.g., G3_IMG50..60)
        seen_hashes.add(file_hash)
        unique_images.append(img_path)

    # Shuffle reproducibly and split 70% train / 15% val / 15% test
    random.shuffle(unique_images)
    n_total = len(unique_images)
    n_train = int(n_total * 0.70)
    n_val = int(n_total * 0.15)

    splits = {
        "train": unique_images[:n_train],
        "val": unique_images[n_train : n_train + n_val],
        "test": unique_images[n_train + n_val :],
    }

    for split_name, files in splits.items():
        for src_path in files:
            # Normalize orientation (EXIF) and save clean RGB image
            with Image.open(src_path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                dst_path = OUT_DIR / split_name / grade / f"{src_path.stem}.jpg"
                img.save(dst_path, format="JPEG", quality=95)

    print(
        f"{grade}: {n_total} unique -> "
        f"Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}"
    )

print("\nSaved clean split dataset to:", OUT_DIR.resolve())
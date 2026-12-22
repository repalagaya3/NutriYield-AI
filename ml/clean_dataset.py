import hashlib
from pathlib import Path
from PIL import Image

dataset_dir = Path("datasets/groundnut_grades/Groundnut Dataset of Three Grades")
classes = ["Grade1", "Grade2", "Grade3"]
image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

corrupted_files = []
seen_hashes = {}
duplicates = []
valid_counts = {c: 0 for c in classes}

for grade in classes:
    grade_folder = dataset_dir / grade
    for img_path in sorted(grade_folder.iterdir()):
        if img_path.suffix.lower() not in image_exts:
            continue

        # 1. Check for corrupted / unreadable images
        try:
            with Image.open(img_path) as img:
                img.verify()
        except Exception as e:
            corrupted_files.append((img_path, str(e)))
            continue

        # 2. Check for exact duplicate files via MD5 hash
        file_hash = hashlib.md5(img_path.read_bytes()).hexdigest()
        if file_hash in seen_hashes:
            duplicates.append((seen_hashes[file_hash], img_path))
        else:
            seen_hashes[file_hash] = img_path
            valid_counts[grade] += 1

print("\n=== DAY 5: DATASET CLEANING REPORT ===")
print("Valid unique images per class:", valid_counts)
print("Total clean images:", sum(valid_counts.values()))
print("Corrupted images found:", len(corrupted_files))
for path, err in corrupted_files:
    print("  CORRUPTED:", path, "->", err)

print("Exact duplicate images found:", len(duplicates))
for orig, dup in duplicates:
    print("  DUPLICATE:", dup, "is identical to", orig)
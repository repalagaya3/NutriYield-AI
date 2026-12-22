from pathlib import Path
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

dataset_dir = Path("datasets/groundnut_grades/Groundnut Dataset of Three Grades")
classes = ["Grade1", "Grade2", "Grade3"]
image_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

fig, axes = plt.subplots(len(classes), 3, figsize=(12, 10))
fig.suptitle("NutriYield AI — Sample Groundnut Images by Grade", fontsize=14, fontweight="bold")

for row_idx, grade in enumerate(classes):
    grade_folder = dataset_dir / grade
    images = sorted([f for f in grade_folder.iterdir() if f.suffix.lower() in image_exts])
    
    for col_idx in range(3):
        ax = axes[row_idx, col_idx]
        if col_idx < len(images):
            img_path = images[col_idx]
            img = Image.open(img_path)
            img = ImageOps.exif_transpose(img)  # Fixes rotated phone photos
            ax.imshow(img)
            ax.set_title(f"{grade} | {img_path.name}\n{img.size[0]}x{img.size[1]}", fontsize=9)
        ax.axis("off")

plt.tight_layout()
plt.savefig("ml/sample_grades_grid.png", dpi=150)
print("Saved sample grid to ml/sample_grades_grid.png")
plt.show()
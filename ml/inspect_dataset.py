
from pathlib import Path
from PIL import Image
import pandas as pd

dataset_path = Path("datasets/groundnut_grades")

image_extensions = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp"
}

print("\n===================================")
print(" NUTRIYIELD AI - DATASET INSPECTION")
print("===================================")

if not dataset_path.exists():
    print("ERROR: Dataset folder not found!")
    print("Expected location:", dataset_path.resolve())
    raise SystemExit

all_files = [
    file for file in dataset_path.rglob("*")
    if file.is_file()
]

images = [
    file for file in all_files
    if file.suffix.lower() in image_extensions
]

excel_files = [
    file for file in all_files
    if file.suffix.lower() in {".xlsx", ".xls"}
]

csv_files = [
    file for file in all_files
    if file.suffix.lower() == ".csv"
]

print("\nTOTAL FILES:", len(all_files))
print("TOTAL IMAGES:", len(images))
print("TOTAL EXCEL FILES:", len(excel_files))
print("TOTAL CSV FILES:", len(csv_files))

print("\nIMAGE DETAILS")
print("-----------------------------------")

for image_path in images[:15]:
    try:
        with Image.open(image_path) as img:
            print(
                image_path.name,
                "| Size:", img.size,
                "| Format:", img.format
            )
    except Exception as error:
        print("Image error:", image_path.name, error)

print("\nEXCEL FILE DETAILS")
print("-----------------------------------")

for excel_file in excel_files:
    print("\nFILE:", excel_file.name)

    try:
        sheets = pd.read_excel(
            excel_file,
            sheet_name=None
        )

        for sheet_name, data in sheets.items():
            print("\nSHEET:", sheet_name)
            print("COLUMNS:", list(data.columns))
            print(data.head(5).to_string(index=False))

    except Exception as error:
        print("Excel error:", error)

print("\nCSV FILE DETAILS")
print("-----------------------------------")

for csv_file in csv_files:
    print("\nFILE:", csv_file.name)

    try:
        data = pd.read_csv(csv_file)
        print("COLUMNS:", list(data.columns))
        print(data.head(5).to_string(index=False))

    except Exception as error:
        print("CSV error:", error)

print("\n===================================")
print(" DATASET INSPECTION COMPLETED")
print("===================================")

"""
STEP 1 - Look inside the dataset folder (nothing is changed or moved).

What it tells:
  - how many images there are, and their file types
  - whether there are MASK images (needed to train segmentation)
  - whether there is a CSV file with labels (diagnosis, lesion id ...)
  - the size of a few images

"""
import sys
from pathlib import Path
from collections import Counter

from PIL import Image  # pip install pillow

if len(sys.argv) < 2:
    print('Usage: python inspect_dataset.py "path/to/dataset"')
    sys.exit()

root = Path(sys.argv[1])
image_types = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

all_files = [p for p in root.rglob("*") if p.is_file()]
images = [p for p in all_files if p.suffix.lower() in image_types]
csvs = [p for p in all_files if p.suffix.lower() == ".csv"]

print("=== Folder:", root.resolve())
print("Total files:", len(all_files))
print("Image files:", len(images))
print("File types:", Counter(p.suffix.lower() for p in all_files).most_common())

# Which sub-folders hold the images? (e.g. 'images', 'masks', or one folder per class)
print("\n=== Images per sub-folder (first 15):")
for folder, n in Counter(str(p.parent.relative_to(root)) for p in images).most_common(15):
    print(f"  {folder}: {n}")

# Mask files usually have 'mask' or 'segmentation' in the name or folder
masks = [p for p in images if "mask" in str(p).lower() or "segmentation" in str(p).lower()]
print("\n=== Possible mask images:", len(masks))
for p in masks[:3]:
    print("  e.g.", p.relative_to(root))

print("\n=== Example image names:")
for p in images[:5]:
    print("  ", p.relative_to(root))

print("\n=== Image sizes (first 5):")
for p in images[:5]:
    with Image.open(p) as im:
        print(f"  {p.name}: {im.size[0]} x {im.size[1]} pixels, mode {im.mode}")

print("\n=== CSV files:", len(csvs))
for c in csvs:
    print("  ", c.relative_to(root))
    with open(c, encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            print("     ", line.strip()[:150])
            if i == 3:
                break
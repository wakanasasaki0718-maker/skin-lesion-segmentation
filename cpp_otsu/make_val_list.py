"""Writes val_list.txt: one line per validation image, "image_path<TAB>mask_path".
(A tab separates the two paths because the folder names contain spaces.)
Run from inside the cpp_otsu folder:   python make_val_list.py"""
import pandas as pd
df = pd.read_csv("../split.csv")
df = df[df["split"] == "val"]
with open("val_list.txt", "w") as f:
    for img, mask in zip(df["image_path"], df["mask_path"]):
        f.write(f"{img}\t{mask}\n")
print(f"Wrote val_list.txt with {len(df)} images")

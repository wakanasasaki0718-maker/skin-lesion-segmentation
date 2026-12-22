"""
STEP 21 - Compare the C++ and Python Otsu pipelines: same results? how much faster?

1. RESULTS: re-runs the Python version on the same images and checks that every
   image gets the same threshold and the same Dice as the C++ version.
2. SPEED:   times the Python version stage by stage (same stages, same warm-up,
   median) and puts it next to cpp_timing.csv.

Run from the cpp_otsu folder, AFTER ./otsu_seg has made cpp_results.csv:
   python compare_cpp_python.py
"""
import time
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from skimage import color, filters, measure

WARMUP = 10
cpp = pd.read_csv("cpp_results.csv")
items = [l.rstrip("\n").split("\t") for l in open("val_list.txt") if "\t" in l]

rows, times = [], []
for i, (img_path, mask_path) in enumerate(items):
    t = {}
    t0 = time.perf_counter(); rgb = np.array(Image.open(img_path).convert("RGB")); t1 = time.perf_counter()
    grey = color.rgb2gray(rgb); t2 = time.perf_counter()
    smooth = filters.gaussian(grey, sigma=2); t3 = time.perf_counter()
    thr = filters.threshold_otsu(smooth); mask = smooth < thr; t4 = time.perf_counter()
    labels = measure.label(mask)
    if labels.max() > 0:
        sizes = np.bincount(labels.ravel()); sizes[0] = 0
        mask = ndimage.binary_fill_holes(labels == sizes.argmax())
    t5 = time.perf_counter()
    truth = np.array(Image.open(mask_path).convert("L")) > 127
    tot = mask.sum() + truth.sum()
    rows.append({"image_path": img_path, "py_dice": 2 * (mask & truth).sum() / tot if tot else 1.0,
                 "py_threshold": thr})
    if i >= WARMUP:
        times.append({"1 load": t1 - t0, "2 grey": t2 - t1, "3 blur": t3 - t2,
                      "4 otsu": t4 - t3, "5 regions": t5 - t4, "TOTAL": t5 - t0})

py = pd.DataFrame(rows)
both = cpp.merge(py, on="image_path")
diff = (both["cpp_dice"] - both["py_dice"]).abs()
print("=== 1. Do C++ and Python give the same result? ===")
print(f"Images compared: {len(both)}")
print(f"Mean Dice  C++ {both.cpp_dice.mean():.4f}   Python {both.py_dice.mean():.4f}")
print(f"Images with Dice differing by more than 0.01: {(diff > 0.01).sum()}")
print(f"Largest Dice difference: {diff.max():.4f}")
print(f"Largest threshold difference: {(both.threshold - both.py_threshold).abs().max():.5f}")

py_ms = (pd.DataFrame(times) * 1000).median()
cpp_ms = pd.read_csv("cpp_timing.csv").set_index("stage")["median_ms"]
table = pd.DataFrame({"Python ms": py_ms, "C++ ms": cpp_ms})
table["C++ speed-up"] = table["Python ms"] / table["C++ ms"]
print("\n=== 2. Speed per image (median) ===")
print(table.round(3).to_string())
table.to_csv("cpp_vs_python.csv")
print("\nSaved cpp_vs_python.csv")

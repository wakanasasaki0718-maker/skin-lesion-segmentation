"""
 Baseline segmentation with Otsu thresholding (no training).

This is the classical method from your Image Segmentation notes:
  1. Convert the colour photo to grey scale.
  2. Gaussian low-pass filter  -> removes noise and thin hairs a little.
  3. Otsu threshold            -> picks the grey level that best separates
                                  dark lesion from lighter skin.
  4. Clean-up                  -> keep the biggest dark blob, fill its holes.
Then it compares each result with the dermatologist's mask and scores it.

Scores (both go from 0 = no overlap to 1 = perfect):
  Dice = 2 x overlap / (predicted area + true area)
  IoU  = overlap / union      (also called the Jaccard index)

It runs on the VALIDATION images only. The test set stays untouched until
the very end, when we compare Otsu and U-Net once.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures to file without opening a window
import matplotlib.pyplot as plt
from skimage import io, color, filters, measure
from scipy import ndimage

SPLIT_FILE = "split.csv"
SPLIT_TO_USE = "val"
GAUSSIAN_SIGMA = 2  # width of the Gaussian filter in pixels (bigger = smoother)


def otsu_segment(rgb):
    """Return a True/False mask: True = lesion."""
    grey = color.rgb2gray(rgb)                      # values 0 (black) to 1 (white)
    smooth = filters.gaussian(grey, sigma=GAUSSIAN_SIGMA)
    t = filters.threshold_otsu(smooth)              # Otsu's threshold
    mask = smooth < t                               # lesion is DARKER than skin
    labels = measure.label(mask)                    # number each separate blob
    if labels.max() == 0:
        return mask                                 # nothing found
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                                    # 0 = background, ignore
    biggest = labels == sizes.argmax()              # keep the largest blob only
    return ndimage.binary_fill_holes(biggest)


def dice_iou(pred, true):
    overlap = np.logical_and(pred, true).sum()
    total = pred.sum() + true.sum()
    union = np.logical_or(pred, true).sum()
    dice = 2 * overlap / total if total else 1.0
    iou = overlap / union if union else 1.0
    return dice, iou


df = pd.read_csv(SPLIT_FILE)
df = df[df["split"] == SPLIT_TO_USE].reset_index(drop=True)
print(f"Running Otsu on {len(df)} {SPLIT_TO_USE} images ...")

rows, examples = [], []
for i, r in df.iterrows():
    rgb = io.imread(r["image_path"])
    true = io.imread(r["mask_path"])
    if true.ndim == 3:              # some masks are saved as colour (3 channels)
        true = true[:, :, 0]        # use just one channel: they are all the same
    true = true > 127               # white (255) = lesion         # mask: white (255) = lesion
    pred = otsu_segment(rgb)
    d, j = dice_iou(pred, true)
    rows.append({"image_path": r["image_path"], "label": r["label"], "dice": d, "iou": j})
    if i < 8:
        examples.append((rgb, true, pred, d))
    if (i + 1) % 250 == 0:
        print(f"  {i + 1} done")

res = pd.DataFrame(rows)
res.to_csv(f"otsu_{SPLIT_TO_USE}_scores.csv", index=False)

print(f"\n=== Otsu baseline on {SPLIT_TO_USE} ({len(res)} images) ===")
print(f"Mean Dice: {res['dice'].mean():.3f}   Median Dice: {res['dice'].median():.3f}")
print(f"Mean IoU : {res['iou'].mean():.3f}")
print(f"Images with Dice < 0.5 (clear failures): {(res['dice'] < 0.5).sum()}")
print("\nMean Dice per diagnosis:")
print(res.groupby("label")["dice"].mean().round(3).sort_values())

# picture of 8 examples
fig, ax = plt.subplots(len(examples), 3, figsize=(9, 2.6 * len(examples)))
for k, (rgb, true, pred, d) in enumerate(examples):
    for a, img, title in zip(ax[k], (rgb, true, pred),
                             ("Photo", "True mask", f"Otsu (Dice {d:.2f})")):
        a.imshow(img, cmap=None if img.ndim == 3 else "gray")
        a.set_title(title, fontsize=9)
        a.axis("off")
plt.tight_layout()
plt.savefig("otsu_examples.png", dpi=90)
print("\nSaved otsu_val_scores.csv and otsu_examples.png")
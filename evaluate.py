"""
STEP 11 - Fair comparison: U-Net vs Otsu at the ORIGINAL image size (600 x 450).

During training, U-Net was scored on images shrunk to 256 x 256. Otsu was scored
at full size. Here both are scored the same way:
  U-Net: shrink photo to 256 -> predict -> enlarge the probability map back to
         600 x 450 -> threshold at 0.5 -> compare with the full-size true mask.
  Otsu : the same method as otsu_baseline.py, on the same images.

How to run:
  python evaluate.py            -> validation set (use this while developing)
  python evaluate.py --test     -> TEST set. Run this ONCE, at the very end.
  python evaluate.py --model unet_coloraug.pt   -> score a different trained model
  python evaluate.py --model unet_384.pt --size 384   -> a model trained at 384 px
Needs model_def.py and unet_best.pt in the same folder.

Output:
  eval_<split>.csv           Dice and IoU of both methods for every image
  eval_<split>_worst.png     the 6 images where U-Net did worst (error analysis)
"""
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from skimage import color, filters, measure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_def import load_model, SIZE, MEAN, STD

SPLIT = "test" if "--test" in sys.argv else "val"
MODEL = sys.argv[sys.argv.index("--model") + 1] if "--model" in sys.argv else "unet_best.pt"
TAG = "" if MODEL == "unet_best.pt" else "_" + MODEL.replace(".pt", "")
if "--size" in sys.argv:          # input size the model was trained at (default 256)
    SIZE = int(sys.argv[sys.argv.index("--size") + 1])
print("Input size:", SIZE)
print("Model:", MODEL)
BATCH = 16
if SPLIT == "test":
    print("*** Scoring the TEST set. Do this only once, after all choices are final. ***")


def otsu_segment(rgb, sigma=2):
    """Same as otsu_baseline.py."""
    smooth = filters.gaussian(color.rgb2gray(rgb), sigma=sigma)
    mask = smooth < filters.threshold_otsu(smooth)
    labels = measure.label(mask)
    if labels.max() == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == sizes.argmax())


def dice_iou(pred, true):
    overlap = np.logical_and(pred, true).sum()
    total, union = pred.sum() + true.sum(), np.logical_or(pred, true).sum()
    return (2 * overlap / total if total else 1.0), (overlap / union if union else 1.0)


def read_mask(path):
    # convert("L") turns ANY mask format into 0-255 grey: plain grey, RGB, and
    # "palette" PNGs (which store 0/1 colour-table numbers, not 0/255 values)
    return np.array(Image.open(path).convert("L")) > 127


model, device = load_model(MODEL)
mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

df = pd.read_csv("split.csv")
df = df[df["split"] == SPLIT].reset_index(drop=True)
print(f"Scoring {len(df)} {SPLIT} images with U-Net and Otsu ...")

rows = []
for start in range(0, len(df), BATCH):
    part = df.iloc[start:start + BATCH]
    photos = [np.array(Image.open(p).convert("RGB")) for p in part["image_path"]]
    small = np.stack([np.array(Image.fromarray(ph).resize((SIZE, SIZE), Image.BILINEAR))
                      for ph in photos])
    x = torch.from_numpy(small).to(device).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        prob = torch.sigmoid(model((x - mean) / std))
    for k, (ph, (_, r)) in enumerate(zip(photos, part.iterrows())):
        h, w = ph.shape[:2]
        p_full = F.interpolate(prob[k:k + 1], size=(h, w), mode="bilinear",
                               align_corners=False)[0, 0].cpu().numpy()
        unet = p_full > 0.5
        true = read_mask(r["mask_path"])
        otsu = otsu_segment(ph)
        du, iu = dice_iou(unet, true)
        do, io = dice_iou(otsu, true)
        rows.append({"image_path": r["image_path"], "mask_path": r["mask_path"], "label": r["label"],
                     "unet_dice": du, "unet_iou": iu, "otsu_dice": do, "otsu_iou": io})
    if (start // BATCH + 1) % 20 == 0:
        print(f"  {min(start + BATCH, len(df))} / {len(df)}")

res = pd.DataFrame(rows)
res.to_csv(f"eval_{SPLIT}{TAG}.csv", index=False)

print(f"\n=== {SPLIT.upper()} set, original size ({len(res)} images) ===")
summary = pd.DataFrame({
    "Otsu": [res.otsu_dice.mean(), res.otsu_dice.median(), res.otsu_iou.mean(), (res.otsu_dice < 0.5).sum()],
    "U-Net": [res.unet_dice.mean(), res.unet_dice.median(), res.unet_iou.mean(), (res.unet_dice < 0.5).sum()],
}, index=["Mean Dice", "Median Dice", "Mean IoU", "Failures (Dice<0.5)"])
print(summary.round(3).to_string())

print("\nMean Dice per diagnosis:")
per = res.groupby("label").agg(n=("unet_dice", "size"), Otsu=("otsu_dice", "mean"), UNet=("unet_dice", "mean"))
per["gain"] = per["UNet"] - per["Otsu"]
print(per.round(3).sort_values("UNet").to_string())

# error analysis: the 6 worst U-Net images
worst = res.nsmallest(6, "unet_dice").reset_index(drop=True)
fig, ax = plt.subplots(len(worst), 3, figsize=(9, 2.6 * len(worst)))
for i, r in worst.iterrows():
    ph = np.array(Image.open(r["image_path"]).convert("RGB"))
    small = np.array(Image.fromarray(ph).resize((SIZE, SIZE), Image.BILINEAR))
    x = torch.from_numpy(small[None]).to(device).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        p = torch.sigmoid(model((x - mean) / std))
    unet = F.interpolate(p, size=ph.shape[:2], mode="bilinear")[0, 0].cpu().numpy() > 0.5
    panels = [(ph, f"{r['label']}"), (read_mask(r["mask_path"]), "True mask"),
              (unet, f"U-Net (Dice {r['unet_dice']:.2f})")]
    for a, (img, title) in zip(ax[i], panels):
        a.imshow(img, cmap=None if img.ndim == 3 else "gray")
        a.set_title(title, fontsize=8)
        a.axis("off")
plt.tight_layout()
plt.savefig(f"eval_{SPLIT}{TAG}_worst.png", dpi=90)
print(f"\nSaved eval_{SPLIT}{TAG}.csv and eval_{SPLIT}{TAG}_worst.png")
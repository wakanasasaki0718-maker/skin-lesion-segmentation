"""
 Where does the time go? (Stage 1 of the Fixstars-style approach:
measure first, then speed up the slowest part.)

For one image at a time (batch size 1 = the "one patient photo" case) it times
each stage of the U-Net pipeline separately:
  1. load        read the JPEG from disk and decode it
  2. resize      600 x 450 -> 256 x 256
  3. to_device   make a tensor, normalise, copy to the GPU
  4. model       U-Net forward pass on the GPU
  5. postprocess sigmoid, enlarge back to 600 x 450, threshold, copy to CPU
It also times the whole Otsu pipeline for comparison.

Rules for fair timing (used by benchmark studies):
  - 10 warm-up images are run first and NOT counted (the GPU "wakes up").
  - Then 100 images are timed; the MEDIAN is reported (not spoiled by a few
    slow outliers, e.g. the Mac doing something else).
  - torch.mps.synchronize() waits for the GPU to really finish, otherwise the
    GPU time would look almost zero (the GPU works in the background).
"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from skimage import color, filters, measure
from model_def import load_model, SIZE, MEAN, STD

WARMUP, N = 10, 100

model, device = load_model()
mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
std = torch.tensor(STD, device=device).view(1, 3, 1, 1)


def sync():
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def otsu_segment(rgb, sigma=2):
    smooth = filters.gaussian(color.rgb2gray(rgb), sigma=sigma)
    mask = smooth < filters.threshold_otsu(smooth)
    labels = measure.label(mask)
    if labels.max() == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == sizes.argmax())


df = pd.read_csv("split.csv")
paths = df[df["split"] == "val"]["image_path"].tolist()[:WARMUP + N]
print(f"Device: {device}. Warm-up {WARMUP} images, then timing {len(paths) - WARMUP} images ...")

times = []
for i, p in enumerate(paths):
    t = {}
    t0 = time.perf_counter()
    photo = np.array(Image.open(p).convert("RGB"))
    t["1 load"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    small = np.array(Image.fromarray(photo).resize((SIZE, SIZE), Image.BILINEAR))
    t["2 resize"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    x = torch.from_numpy(small[None]).to(device).permute(0, 3, 1, 2).float() / 255
    x = (x - mean) / std
    sync()
    t["3 to_device"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x)
    sync()
    t["4 model"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    prob = torch.sigmoid(logits)
    mask = (F.interpolate(prob, size=photo.shape[:2], mode="bilinear")[0, 0] > 0.5).cpu().numpy()
    t["5 postprocess"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    otsu_segment(photo)
    t["Otsu (whole pipeline, CPU)"] = time.perf_counter() - t0

    if i >= WARMUP:
        times.append(t)

ms = pd.DataFrame(times) * 1000
unet_cols = [c for c in ms.columns if c[0].isdigit()]
ms["U-Net total"] = ms[unet_cols].sum(axis=1)
med = ms.median()
table = pd.DataFrame({"median ms": med.round(2)})
table["% of U-Net total"] = (100 * med / med["U-Net total"]).round(1)
table.loc[["Otsu (whole pipeline, CPU)"], "% of U-Net total"] = np.nan
print("\n=== Time per image (median of", len(ms), "images) ===")
print(table.to_string())
print(f"\nU-Net: {1000 / med['U-Net total']:.1f} images per second (batch size 1)")
slowest = med[unet_cols].idxmax()
print(f"Slowest U-Net stage (the bottleneck to attack first): {slowest}")
table.to_csv("profile_results.csv")
print("Saved profile_results.csv")

"""
 Accuracy experiments WITHOUT retraining (validation set only).

Three ideas, chosen from the worst-15 analysis:
  1. THRESHOLD  The model gives a probability per pixel; we cut it at 0.5.
                Most failures MISS the pale edge, so a lower cut-off may help.
                Tried: 0.30, 0.35 ... 0.70
  2. TTA        Test-time augmentation: predict on flipped / rotated copies of
                the photo, turn each prediction back, and average them.
                none = 1 prediction, flip4 = 4 (flips), d4 = 8 (flips + 90-degree turns)
  3. BLOB       Keep only the largest connected region and fill its holes
                (fixes "split into pieces").  no / yes
Every combination (3 TTA x 9 thresholds x 2 blob = 54) is scored on the same
1,500 validation images at the original size, and the extra time is measured.

Note: we pick the best settings ON the validation set, so the validation score
of the winner is slightly optimistic. The test set (used once at the end)
gives the honest number.

"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from skimage import measure
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_def import load_model, SIZE, MEAN, STD

THRESHOLDS = np.round(np.arange(0.30, 0.701, 0.05), 2)
BATCH = 16

model, device = load_model()
mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
std = torch.tensor(STD, device=device).view(1, 3, 1, 1)


def sync():
    if device == "mps":
        torch.mps.synchronize()


# 8 transforms of the square: (number of 90-degree turns, flip left-right?)
D4 = [(k, f) for f in (False, True) for k in range(4)]
FLIP4 = [(0, False), (0, True), (2, False), (2, True)]  # identity, h-flip, 180 turn, v-flip


def predict(x, transforms):
    """Average prediction over the given transforms (each one undone afterwards)."""
    total = 0
    for k, flip in transforms:
        t = torch.rot90(x, k, (2, 3))
        if flip:
            t = t.flip(3)
        p = torch.sigmoid(model(t))
        if flip:
            p = p.flip(3)
        total = total + torch.rot90(p, -k, (2, 3))
    return total / len(transforms)


def largest_blob(mask):
    labels = measure.label(mask)
    if labels.max() <= 1:
        return ndimage.binary_fill_holes(mask)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == sizes.argmax())


def dice(pred, true):
    total = pred.sum() + true.sum()
    return 2 * np.logical_and(pred, true).sum() / total if total else 1.0


df = pd.read_csv("split.csv")
df = df[df["split"] == "val"].reset_index(drop=True)
modes = {"none": [(0, False)], "flip4": FLIP4, "d4": D4}
scores = {(m, t, b): [] for m in modes for t in THRESHOLDS for b in ("no", "yes")}
model_time = {m: 0.0 for m in modes}
print(f"Running {len(scores)} combinations on {len(df)} validation images ...")

for start in range(0, len(df), BATCH):
    part = df.iloc[start:start + BATCH]
    photos = [np.array(Image.open(p).convert("RGB")) for p in part["image_path"]]
    trues = [np.array(Image.open(p).convert("L")) > 127 for p in part["mask_path"]]
    small = np.stack([np.array(Image.fromarray(ph).resize((SIZE, SIZE), Image.BILINEAR))
                      for ph in photos])
    x = (torch.from_numpy(small).to(device).permute(0, 3, 1, 2).float() / 255 - mean) / std
    for m, tr in modes.items():
        sync(); t0 = time.perf_counter()
        with torch.no_grad():
            prob = predict(x, tr)
        sync(); model_time[m] += time.perf_counter() - t0
        for k, (ph, true) in enumerate(zip(photos, trues)):
            p = F.interpolate(prob[k:k + 1], size=ph.shape[:2], mode="bilinear",
                              align_corners=False)[0, 0].cpu().numpy()
            for t in THRESHOLDS:
                raw = p > t
                scores[(m, t, "no")].append(dice(raw, true))
                scores[(m, t, "yes")].append(dice(largest_blob(raw), true))
    done = min(start + BATCH, len(df))
    if (start // BATCH + 1) % 20 == 0:
        print(f"  {done} / {len(df)}")

labels = df["label"].values
rows = []
for (m, t, b), d in scores.items():
    d = np.array(d)
    rows.append({"TTA": m, "threshold": t, "largest_blob": b,
                 "mean_dice": d.mean(), "median_dice": np.median(d),
                 "failures_<0.5": int((d < 0.5).sum()), "below_0.8": int((d < 0.8).sum()),
                 "BCC": d[labels == "Basal cell carcinoma"].mean(),
                 "actinic_ker": d[labels == "Solar or actinic keratosis"].mean(),
                 "melanoma": d[labels == "Melanoma, NOS"].mean(),
                 "model_ms_per_image": 1000 * model_time[m] / len(df)})
res = pd.DataFrame(rows)
res.to_csv("accuracy_experiments.csv", index=False)

cols = ["TTA", "threshold", "largest_blob", "mean_dice", "median_dice", "failures_<0.5",
        "below_0.8", "BCC", "actinic_ker", "melanoma", "model_ms_per_image"]
base = res[(res.TTA == "none") & (res.threshold == 0.5) & (res.largest_blob == "no")]
print("\n=== BASELINE (no TTA, threshold 0.5, no blob step) ===")
print(base[cols].round(3).to_string(index=False))
print("\n=== TOP 10 combinations by mean Dice ===")
print(res.sort_values("mean_dice", ascending=False)[cols].head(10).round(3).to_string(index=False))
print("\n=== ONE change at a time (everything else at baseline) ===")
print("-- threshold (no TTA, no blob):")
print(res[(res.TTA == "none") & (res.largest_blob == "no")][cols].round(3).to_string(index=False))
print("-- TTA (threshold 0.5, no blob):")
print(res[(res.threshold == 0.5) & (res.largest_blob == "no")][cols].round(3).to_string(index=False))
print("-- largest blob (no TTA, threshold 0.5):")
print(res[(res.TTA == "none") & (res.threshold == 0.5)][cols].round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
for (m, b), g in res.groupby(["TTA", "largest_blob"]):
    ax.plot(g.threshold, g.mean_dice, "o-" if b == "yes" else "s--", label=f"TTA={m}, blob={b}")
ax.set_xlabel("probability threshold"); ax.set_ylabel("mean Dice (validation)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("accuracy_threshold.png", dpi=90)
print("\nSaved accuracy_experiments.csv and accuracy_threshold.png")

"""
Show the N images where U-Net did worst (error analysis).
Uses the scores already saved by evaluate.py, so it does NOT re-score
all 1,500 images. It only re-predicts the N images it shows.

Columns: photo | true mask | U-Net mask | outlines on the photo
         (green = true border, red = U-Net border)
"""
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from skimage import segmentation
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_def import load_model, SIZE, MEAN, STD

N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
res = pd.read_csv("eval_val.csv")
worst = res.nsmallest(N, "unet_dice").reset_index(drop=True)

model, device = load_model()
mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

fig, ax = plt.subplots(N, 4, figsize=(12, 2.4 * N))
for i, r in worst.iterrows():
    photo = np.array(Image.open(r["image_path"]).convert("RGB"))
    true = np.array(Image.open(r["mask_path"]).convert("L")) > 127
    small = np.array(Image.fromarray(photo).resize((SIZE, SIZE), Image.BILINEAR))
    x = torch.from_numpy(small[None]).to(device).permute(0, 3, 1, 2).float() / 255
    with torch.no_grad():
        p = torch.sigmoid(model((x - mean) / std))
    unet = F.interpolate(p, size=photo.shape[:2], mode="bilinear")[0, 0].cpu().numpy() > 0.5

    overlay = photo.copy()
    overlay[segmentation.find_boundaries(true, mode="thick")] = [0, 255, 0]   # green = truth
    overlay[segmentation.find_boundaries(unet, mode="thick")] = [255, 0, 0]   # red = U-Net

    name = r["image_path"].split("/")[-1].replace(".jpg", "")
    panels = [(photo, f"#{i + 1} {name}\n{r['label']}"), (true, "True mask"),
              (unet, f"U-Net  Dice {r['unet_dice']:.2f}  (Otsu {r['otsu_dice']:.2f})"),
              (overlay, "green = true, red = U-Net")]
    for a, (img, title) in zip(ax[i], panels):
        a.imshow(img, cmap=None if img.ndim == 3 else "gray")
        a.set_title(title, fontsize=8)
        a.axis("off")

plt.tight_layout()
plt.savefig(f"worst_{N}.png", dpi=80)
print(f"Saved worst_{N}.png")
print(worst[["image_path", "label", "unet_dice", "otsu_dice"]]
      .assign(image_path=worst["image_path"].str.split("/").str[-1])
      .round(3).to_string(index=False))

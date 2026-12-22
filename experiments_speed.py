"""
Speed experiments (the model was 73% of the time -> speed up the model).

Starting point (BASELINE): fp32, normal memory layout, 256 x 256 input, batch 16.
Then ONE change at a time:
  1. PRECISION    fp32 (32-bit numbers) -> fp16 / bf16 (16-bit): half the memory,
                  usually faster on GPUs, tiny rounding differences.
  2. LAYOUT       "channels_last" (NHWC): stores the 3 colour values of a pixel
                  next to each other in memory, which some GPU kernels prefer.
  3. RESOLUTION   256 -> 224 / 192 / 160 / 128 px. The model was TRAINED at 256,
                  so smaller inputs may lose accuracy (retraining at that size
                  would recover some of it - a later experiment).
  4. BATCH SIZE   1 / 4 / 16 / 32 images per run: bigger batches use the GPU
                  better (more images per second) but each batch waits longer.
Finally the COMBINED best settings.

For every setting it measures:
  speed    model time only (the bottleneck): 10 warm-up runs, then the median
           of 50 timed runs, with torch.mps.synchronize() so the GPU really finished
  accuracy mean Dice + BCC Dice on all 1,500 validation images, original size,
           threshold 0.5 (our chosen settings)
Rule decided BEFORE looking at results: a speed-up is ACCEPTED only if mean Dice
drops by less than 0.005 (0.5 points), like the "under 0.5%" check in
Fixstars' PSPNet quantization blog post.

"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_def import load_model, MEAN, STD

RESOLUTIONS = [256, 224, 192, 160, 128]
WARMUP, REPEATS = 10, 50
ACCEPT_DROP = 0.005

base_model, device = load_model()
print("Device:", device)


def sync():
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------- load data once
df = pd.read_csv("split.csv")
df = df[df["split"] == "val"].reset_index(drop=True)
print(f"Loading {len(df)} validation images once (all sizes) ...")
small = {r: [] for r in RESOLUTIONS}
masks, labels = [], df["label"].values
for p, mp in zip(df["image_path"], df["mask_path"]):
    photo = Image.open(p).convert("RGB")
    for r in RESOLUTIONS:
        small[r].append(np.array(photo.resize((r, r), Image.BILINEAR)))
    masks.append(np.array(Image.open(mp).convert("L")) > 127)
small = {r: np.stack(v) for r, v in small.items()}
H, W = masks[0].shape
same_size = all(m.shape == (H, W) for m in masks)
true_all = torch.from_numpy(np.stack(masks)).to(device) if same_size else None
mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
std = torch.tensor(STD, device=device).view(1, 3, 1, 1)


def make_model(dtype, channels_last):
    m = load_model()[0]
    if channels_last:
        m = m.to(memory_format=torch.channels_last)
    return m.to(dtype)


def to_input(arr, dtype, channels_last):
    x = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float() / 255
    x = ((x - mean) / std).to(dtype)
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x.contiguous()


@torch.no_grad()
def time_model(model, res, batch, dtype, channels_last):
    x = to_input(small[res][:batch], dtype, channels_last)
    for _ in range(WARMUP):
        model(x)
    sync()
    t = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        model(x)
        sync()
        t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t))


@torch.no_grad()
def accuracy(model, res, dtype, channels_last):
    dices = []
    for s in range(0, len(df), 16):
        x = to_input(small[res][s:s + 16], dtype, channels_last)
        prob = torch.sigmoid(model(x).float())
        if same_size:
            pred = F.interpolate(prob, size=(H, W), mode="bilinear", align_corners=False)[:, 0] > 0.5
            true = true_all[s:s + 16]
            inter = (pred & true).sum((1, 2)).float()
            total = (pred.sum((1, 2)) + true.sum((1, 2))).float()
            d = torch.where(total > 0, 2 * inter / total.clamp(min=1), torch.ones_like(total))
            dices.append(d.cpu().numpy())
        else:
            for k in range(prob.shape[0]):
                m = torch.from_numpy(masks[s + k]).to(device)
                pr = F.interpolate(prob[k:k + 1], size=m.shape, mode="bilinear")[0, 0] > 0.5
                tot = (pr.sum() + m.sum()).item()
                dices.append([2 * (pr & m).sum().item() / tot if tot else 1.0])
    d = np.concatenate(dices)
    return d.mean(), d[labels == "Basal cell carcinoma"].mean()


# ---------------------------------------------------------- the experiments
base = dict(dtype=torch.float32, channels_last=False, res=256, batch=16)
configs = [("BASELINE fp32", base)]
configs += [("precision fp16", {**base, "dtype": torch.float16}),
            ("precision bf16", {**base, "dtype": torch.bfloat16}),
            ("layout channels_last", {**base, "channels_last": True})]
configs += [(f"resolution {r}", {**base, "res": r}) for r in RESOLUTIONS[1:]]
configs += [(f"batch {b}", {**base, "batch": b}) for b in (1, 4, 32)]

rows, acc_cache = [], {}


def run(name, c):
    try:
        model = make_model(c["dtype"], c["channels_last"])
        ms_batch = time_model(model, c["res"], c["batch"], c["dtype"], c["channels_last"])
        key = (c["dtype"], c["channels_last"], c["res"])        # batch size does not change results
        if key not in acc_cache:
            acc_cache[key] = accuracy(model, c["res"], c["dtype"], c["channels_last"])
        dice_mean, dice_bcc = acc_cache[key]
        row = {"setting": name, "precision": str(c["dtype"]).replace("torch.", ""),
               "channels_last": c["channels_last"], "resolution": c["res"], "batch": c["batch"],
               "ms_per_batch": ms_batch, "ms_per_image": ms_batch / c["batch"],
               "images_per_s": 1000 * c["batch"] / ms_batch,
               "mean_dice": dice_mean, "BCC_dice": dice_bcc}
        print(f"  {name:24s} {row['ms_per_image']:7.2f} ms/image   Dice {dice_mean:.4f}")
    except Exception as e:  # e.g. a precision this GPU/PyTorch does not support
        print(f"  {name:24s} NOT SUPPORTED here: {type(e).__name__}: {str(e)[:80]}")
        row = {"setting": name, "precision": str(c["dtype"]).replace("torch.", ""),
               "channels_last": c["channels_last"], "resolution": c["res"], "batch": c["batch"]}
    rows.append(row)
    return row


print("\nRunning one change at a time ...")
for name, c in configs:
    run(name, c)

# ---------------------------------------------------------- combine the winners
res = pd.DataFrame(rows)
b = res.iloc[0]
res["speedup"] = b["ms_per_image"] / res["ms_per_image"]
res["dice_change"] = res["mean_dice"] - b["mean_dice"]
res["accepted"] = (res["dice_change"] > -ACCEPT_DROP) & (res["speedup"] > 1.05)

best = dict(base)
ok = res[res["accepted"]]
prec = ok[ok.setting.str.startswith("precision")].sort_values("ms_per_image")
if len(prec):
    best["dtype"] = {"float16": torch.float16, "bfloat16": torch.bfloat16}[prec.iloc[0]["precision"]]
if (ok.setting == "layout channels_last").any():
    best["channels_last"] = True
reso = ok[ok.setting.str.startswith("resolution")].sort_values("resolution")
if len(reso):
    best["res"] = int(reso.iloc[0]["resolution"])
print("\nCombining every accepted change ...")
run("COMBINED", best)

res = pd.DataFrame(rows)
res["speedup"] = b["ms_per_image"] / res["ms_per_image"]
res["dice_change"] = res["mean_dice"] - b["mean_dice"]
res["accepted"] = np.where(res["mean_dice"].isna(), "n/a",
                   np.where((res["dice_change"] > -ACCEPT_DROP) & (res["speedup"] > 1.05), "yes", "no"))
res.loc[0, "accepted"] = "baseline"
res.to_csv("speed_experiments.csv", index=False)

n_params = sum(p.numel() for p in base_model.parameters())
print(f"\nModel size: {n_params / 1e6:.1f} million weights = "
      f"{n_params * 4 / 1e6:.1f} MB in fp32, {n_params * 2 / 1e6:.1f} MB in fp16")
cols = ["setting", "ms_per_image", "images_per_s", "speedup", "mean_dice", "dice_change",
        "BCC_dice", "accepted"]
print(f"\n=== Results (accept = faster AND Dice drop < {ACCEPT_DROP}) ===")
print(res[cols].round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 5))
ok_rows = res.dropna(subset=["mean_dice"])
for _, r in ok_rows.iterrows():
    color = "grey" if r["setting"].startswith("BASELINE") else (
        "green" if r["accepted"] == "yes" else "red")
    ax.scatter(r["ms_per_image"], r["mean_dice"], color=color)
    ax.annotate(r["setting"], (r["ms_per_image"], r["mean_dice"]), fontsize=7,
                xytext=(4, 2), textcoords="offset points")
ax.axhline(b["mean_dice"] - ACCEPT_DROP, ls="--", color="grey", lw=0.8)
ax.text(ok_rows["ms_per_image"].min(), b["mean_dice"] - ACCEPT_DROP + 0.001,
        "accept line (-0.005 Dice)", fontsize=7)
ax.set_xlabel("model time per image (ms)  <- faster")
ax.set_ylabel("mean Dice (validation)  higher = better")
ax.set_title("Speed vs accuracy (green = accepted, red = rejected)")
plt.tight_layout()
plt.savefig("speed_vs_accuracy.png", dpi=90)
print("\nSaved speed_experiments.csv and speed_vs_accuracy.png")

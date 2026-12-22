"""
Did the bottleneck move? (Amdahl's law)

Re-times the WHOLE pipeline, one image at a time (batch 1 = one patient photo),
for three settings, on the same 100 validation images:
  A  fp32, 256 px   (original)
  B  fp16, 256 px   (safe speed-up: no accuracy change)
  C  fp16, 224 px   (fast speed-up: Dice -0.0017)
Stages: 1 load, 2 resize, 3 to_device, 4 model, 5 postprocess.

Amdahl's law: speeding up ONE part only speeds up the whole by
    1 / ((1 - p) + p / s)
where p = share of time that part had, s = how much faster it became.
The script prints this prediction next to the measured value.

"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from model_def import load_model, MEAN, STD

WARMUP, N = 10, 100
SETTINGS = {"A fp32 256": (torch.float32, 256),
            "B fp16 256": (torch.float16, 256),
            "C fp16 224": (torch.float16, 224)}

model32, device = load_model()
mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
std = torch.tensor(STD, device=device).view(1, 3, 1, 1)


def sync():
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


df = pd.read_csv("split.csv")
paths = df[df["split"] == "val"]["image_path"].tolist()[:WARMUP + N]

results = {}
for name, (dtype, size) in SETTINGS.items():
    model = load_model()[0].to(dtype)
    times = []
    for i, p in enumerate(paths):
        t = {}
        t0 = time.perf_counter()
        photo = np.array(Image.open(p).convert("RGB"))
        t["1 load"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        small = np.array(Image.fromarray(photo).resize((size, size), Image.BILINEAR))
        t["2 resize"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        x = torch.from_numpy(small[None]).to(device).permute(0, 3, 1, 2).float() / 255
        x = ((x - mean) / std).to(dtype)
        sync()
        t["3 to_device"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = model(x)
        sync()
        t["4 model"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        prob = torch.sigmoid(logits.float())
        mask = (F.interpolate(prob, size=photo.shape[:2], mode="bilinear")[0, 0] > 0.5).cpu().numpy()
        t["5 postprocess"] = time.perf_counter() - t0
        if i >= WARMUP:
            times.append(t)
    med = (pd.DataFrame(times) * 1000).median()
    med["TOTAL"] = med.sum()
    results[name] = med
    print(f"  {name}: total {med['TOTAL']:.2f} ms per image")

ms = pd.DataFrame(results)
share = (100 * ms / ms.loc["TOTAL"]).round(1)
table = pd.concat({"ms": ms.round(2), "% of total": share}, axis=1)
print("\n=== Time per image, batch 1 (median of", N, "images) ===")
print(table.to_string())

a = ms["A fp32 256"]
print("\n=== Whole-pipeline speed-up vs A, and Amdahl's law prediction ===")
p = a["4 model"] / a["TOTAL"]
for name in list(SETTINGS)[1:]:
    s = a["4 model"] / ms[name]["4 model"]
    predicted = 1 / ((1 - p) + p / s)
    measured = a["TOTAL"] / ms[name]["TOTAL"]
    print(f"  {name}: model {s:.2f}x faster -> whole pipeline predicted {predicted:.2f}x, "
          f"measured {measured:.2f}x")
for name in SETTINGS:
    stages = ms[name].drop("TOTAL")
    print(f"  Bottleneck in {name}: {stages.idxmax()} ({share[name][stages.idxmax()]}%), "
          f"pre-processing (1+2+3) = {share[name][['1 load', '2 resize', '3 to_device']].sum():.1f}%")
table.to_csv("profile_compare.csv")
print("\nSaved profile_compare.csv")

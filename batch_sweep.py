"""
Test the hypothesis: "fp16 helps little at batch 1 because the GPU
time is dominated by the fixed cost of launching each of the many small layer
operations, not by the arithmetic."

If the hypothesis is right:
  - ms per image should fall a lot as the batch grows (fixed cost is shared)
  - the fp16 speed-up (fp32 time / fp16 time) should GROW with batch size
  - fp32 and fp16 should take almost the same time at batch 1

Model time only (the bottleneck), 256 px, 10 warm-up runs, median of 50 runs.
How to run:  python batch_sweep.py      (about 2-4 minutes)
Output:      batch_sweep.csv, batch_sweep.png
"""
import time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from model_def import load_model, SIZE

BATCHES = [1, 2, 4, 8, 16, 32]
WARMUP, REPEATS = 10, 50
_, device = load_model()


def sync():
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


rows = []
for dtype in (torch.float32, torch.float16):
    model = load_model()[0].to(dtype)
    for b in BATCHES:
        x = torch.randn(b, 3, SIZE, SIZE, device=device, dtype=dtype)  # timing only
        with torch.no_grad():
            for _ in range(WARMUP):
                model(x)
            sync()
            t = []
            for _ in range(REPEATS):
                t0 = time.perf_counter()
                model(x)
                sync()
                t.append(time.perf_counter() - t0)
        ms = 1000 * float(np.median(t))
        rows.append({"precision": str(dtype).replace("torch.", ""), "batch": b,
                     "ms_per_batch": ms, "ms_per_image": ms / b, "images_per_s": 1000 * b / ms})
        print(f"  {rows[-1]['precision']:8s} batch {b:2d}: {ms / b:6.2f} ms per image")

res = pd.DataFrame(rows)
wide = res.pivot(index="batch", columns="precision", values="ms_per_image")
wide["fp16_speedup"] = wide["float32"] / wide["float16"]
print("\n=== ms per image, and fp16 speed-up at each batch size ===")
print(wide.round(2).to_string())
res.to_csv("batch_sweep.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for p, g in res.groupby("precision"):
    ax[0].plot(g.batch, g.ms_per_image, "o-", label=p)
ax[0].set_xscale("log", base=2); ax[0].set_xlabel("batch size"); ax[0].set_ylabel("ms per image")
ax[0].set_title("Time per image"); ax[0].legend()
ax[1].plot(wide.index, wide.fp16_speedup, "o-", color="purple")
ax[1].axhline(1, color="grey", lw=0.8)
ax[1].set_xscale("log", base=2); ax[1].set_xlabel("batch size"); ax[1].set_ylabel("fp32 time / fp16 time")
ax[1].set_title("fp16 speed-up vs batch size")
plt.tight_layout(); plt.savefig("batch_sweep.png", dpi=90)
print("\nSaved batch_sweep.csv and batch_sweep.png")

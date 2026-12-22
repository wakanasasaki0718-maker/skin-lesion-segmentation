"""
 Kernel fusion / compilation experiment (batch 1 = one patient photo).

Idea: at batch 1 the GPU seems to spend most of its time on the fixed cost of
launching many small operations. Compilers can FUSE several operations into
one (e.g. convolution + batch-norm + ReLU), so there are fewer launches.

Variants (each one skipped with a message if it does not work on this Mac):
  eager fp32 / eager fp16    normal PyTorch (the reference)
  compile fp32 / fp16        torch.compile: PyTorch's own compiler (experimental on Mac GPUs)
  CoreML GPU / ALL           Apple's model format; the converter fuses layers.
                             "ALL" lets macOS also use the Neural Engine (Apple's AI chip).
                             Needs:  pip install coremltools

For every variant that works:
  speed     batch 1, 10 warm-ups, median of 100 runs (whole model call)
  accuracy  mean Dice + BCC Dice on all 1,500 validation images (threshold 0.5)
Acceptance rule (same as before): faster AND Dice drop < 0.005.
"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from model_def import load_model, SIZE, MEAN, STD

WARMUP, REPEATS = 10, 100
ACCEPT_DROP = 0.005
_, device = load_model()
print("Device:", device)


def sync():
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- data (once)
df = pd.read_csv("split.csv")
df = df[df["split"] == "val"].reset_index(drop=True)
labels = df["label"].values
print(f"Loading {len(df)} validation images ...")
mean_np = np.array(MEAN, np.float32).reshape(1, 3, 1, 1)
std_np = np.array(STD, np.float32).reshape(1, 3, 1, 1)
inputs, masks = [], []
for p, mp in zip(df["image_path"], df["mask_path"]):
    small = np.array(Image.open(p).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
    x = small.transpose(2, 0, 1)[None].astype(np.float32) / 255
    inputs.append(((x - mean_np) / std_np).astype(np.float32))   # 1 x 3 x 256 x 256
    masks.append(np.array(Image.open(mp).convert("L")) > 127)


def dice_scores(predict):
    """predict(np input 1x3xHxW float32) -> np probability 1x1xHxW."""
    d = []
    for x, m in zip(inputs, masks):
        prob = torch.from_numpy(np.asarray(predict(x), np.float32))
        pred = F.interpolate(prob, size=m.shape, mode="bilinear", align_corners=False)[0, 0].numpy() > 0.5
        tot = pred.sum() + m.sum()
        d.append(2 * np.logical_and(pred, m).sum() / tot if tot else 1.0)
    d = np.array(d)
    return d.mean(), d[labels == "Basal cell carcinoma"].mean()


def time_it(predict, x):
    for _ in range(WARMUP):
        predict(x)
    t = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        predict(x)
        t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t))


rows = []


def try_variant(name, build):
    print(f"\n--- {name} ---")
    try:
        t0 = time.perf_counter()
        predict = build()
        predict(inputs[0])          # first call (compiling happens here)
        print(f"  ready after {time.perf_counter() - t0:.1f} s")
        ms = time_it(predict, inputs[0])
        print(f"  {ms:.2f} ms per image (batch 1). Scoring 1,500 images ...")
        dm, db = dice_scores(predict)
        rows.append({"variant": name, "ms_per_image": ms, "mean_dice": dm, "BCC_dice": db})
        print(f"  Dice {dm:.4f}  BCC {db:.4f}")
    except Exception as e:
        print(f"  NOT AVAILABLE: {type(e).__name__}: {str(e)[:150]}")
        rows.append({"variant": name, "note": f"not available: {type(e).__name__}"})


def torch_predictor(model, dtype):
    def predict(x):
        with torch.no_grad():
            out = torch.sigmoid(model(torch.from_numpy(x).to(device, dtype)).float())
        sync()
        return out.cpu().numpy()
    return predict


def eager(dtype):
    return lambda: torch_predictor(load_model()[0].to(dtype), dtype)


def compiled(dtype):
    return lambda: torch_predictor(torch.compile(load_model()[0].to(dtype)), dtype)


def coreml(units):
    def build():
        import coremltools as ct
        model = load_model()[0].cpu().float().eval()
        traced = torch.jit.trace(model, torch.from_numpy(inputs[0]))
        ml = ct.convert(traced, inputs=[ct.TensorType(name="x", shape=(1, 3, SIZE, SIZE))],
                        compute_units=getattr(ct.ComputeUnit, units),
                        compute_precision=ct.precision.FLOAT16,
                        convert_to="mlprogram", minimum_deployment_target=ct.target.macOS13)
        out_name = ml.get_spec().description.output[0].name

        def predict(x):
            logits = ml.predict({"x": x})[out_name]
            return 1 / (1 + np.exp(-logits.astype(np.float32)))
        return predict
    return build


try_variant("eager fp32 (reference)", eager(torch.float32))
try_variant("eager fp16", eager(torch.float16))
try_variant("torch.compile fp32", compiled(torch.float32))
try_variant("torch.compile fp16", compiled(torch.float16))
try_variant("CoreML fp16, GPU only", coreml("CPU_AND_GPU"))
try_variant("CoreML fp16, ALL (incl. Neural Engine)", coreml("ALL"))

res = pd.DataFrame(rows)
ref = res.iloc[0]
if "ms_per_image" in res and pd.notna(ref.get("ms_per_image")):
    res["speedup"] = ref["ms_per_image"] / res["ms_per_image"]
    res["dice_change"] = res["mean_dice"] - ref["mean_dice"]
    res["accepted"] = np.where(res["mean_dice"].isna(), "n/a",
                       np.where((res["dice_change"] > -ACCEPT_DROP) & (res["speedup"] > 1.05), "yes", "no"))
    res.loc[0, "accepted"] = "reference"
print("\n=== Batch-1 results ===")
print(res.round(4).to_string(index=False))
res.to_csv("fusion_test.csv", index=False)
print("\nSaved fusion_test.csv")

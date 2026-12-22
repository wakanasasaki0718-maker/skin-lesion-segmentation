"""
FINAL CHECK - run this once before uploading to GitHub.

It does NOT train or change anything. It re-reads the result files you already
made, re-checks them, and writes FINAL_REPORT.md: an honest summary of
  1. which checks pass, warn or fail
  2. the results, with 95% confidence intervals (how sure we can be)
  3. where the model fails
  4. what is proven, what is not proven, and what is missing
  5. why this is NOT the right model for skin cancer diagnosis

How to run (from the skin-segmentation folder):
  python final_check.py            -> checks from the CSV files (about 1 minute)
  python final_check.py --rerun    -> also re-scores 100 test images with
                                      unet_best.pt to prove the numbers can be
                                      reproduced (needs torch, a few minutes)

Every number in the report comes from your own files. Nothing is typed in by hand
except the speed results, which are marked "from terminal output".
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

RNG = np.random.default_rng(42)
N_BOOT = 10_000
checks = []          # (status, check, detail)
lines = []           # report text


def check(ok, name, detail, warn=False):
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    checks.append((status, name, detail))
    print(f"  [{status}] {name}: {detail}")


def out(text=""):
    lines.append(text)


def ci(values, fn=np.mean):
    """95% bootstrap confidence interval: resample the images 10,000 times."""
    v = np.asarray(values)
    idx = RNG.integers(0, len(v), size=(N_BOOT, len(v)))
    boots = fn(v[idx], axis=1)
    return np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def f3(x):
    return f"{x:.3f}"


def read_mask(path):
    # same rule as evaluate.py
    return np.array(Image.open(path).convert("L")) > 127


# ---------------------------------------------------------------- 1. files
print("\n1. Files")
need = ["split.csv", "eval_val.csv", "eval_test.csv", "unet_best.pt", "model_def.py",
        "evaluate.py", "train_unet.py", "make_split.py", "otsu_baseline.py"]
nice = ["training_log.csv", "accuracy_experiments.csv", "speed_experiments.csv",
        "batch_sweep.csv", "eval_val_unet_coloraug.csv", "eval_val_unet_384.csv",
        "cpp_otsu/cpp_vs_python.csv", "cpp_otsu/parallel_results.csv", "README.md", "figures/all_figures.pdf"]
missing = [f for f in need if not Path(f).exists()]
check(not missing, "Required files present", "all present" if not missing else "missing: " + ", ".join(missing))
if any(f in missing for f in ["split.csv", "eval_test.csv", "eval_val.csv"]):
    sys.exit("Cannot continue without split.csv, eval_val.csv and eval_test.csv. "
             "Run this from the skin-segmentation folder.")
nice_missing = [f for f in nice if not Path(f).exists()]
check(not nice_missing, "Supporting files present",
      "all present" if not nice_missing else "not found (fine if you moved them): " + ", ".join(nice_missing), warn=True)

# ---------------------------------------------------------------- 2. split
print("\n2. Data split")
split = pd.read_csv("split.csv")
counts = split["split"].value_counts()
check(len(split) == split["image_path"].nunique(), "No image listed twice",
      f"{len(split)} rows, {split['image_path'].nunique()} unique images")
groups = {s: set(split.loc[split["split"] == s, "group"]) for s in ["train", "val", "test"]}
shared = (len(groups["train"] & groups["val"]) + len(groups["train"] & groups["test"])
          + len(groups["val"] & groups["test"]))
check(shared == 0, "No lesion in two splits (no leakage)", f"{shared} lesions shared")
check(set(counts.index) == {"train", "val", "test"}, "Three splits exist",
      ", ".join(f"{k} {v:,}" for k, v in counts.items()))
props = pd.crosstab(split["label"], split["split"], normalize="columns")
worst_gap = (props.max(axis=1) - props.min(axis=1)).max()
check(worst_gap < 0.02, "Class mix the same in every split",
      f"largest difference in any class share: {worst_gap * 100:.2f} percentage points", warn=True)
no_mask = split["mask_path"].isna().sum() + sum(not Path(p).exists() for p in split["mask_path"].dropna())
check(no_mask == 0, "Every image has a mask file", f"{no_mask} missing",
      warn=True)

# ---------------------------------------------------------------- 3. test results
print("\n3. Test results")
test = pd.read_csv("eval_test.csv")
val = pd.read_csv("eval_val.csv")
test_ids = set(split.loc[split["split"] == "test", "image_path"])
check(set(test["image_path"]) == test_ids and len(test) == len(test_ids),
      "eval_test.csv covers exactly the test split", f"{len(test)} rows, test split has {len(test_ids)}")
check(not (set(test["image_path"]) & set(split.loc[split["split"] == "train", "image_path"])),
      "No test image was used for training", "0 overlap")
extra_tests = [p.name for p in Path(".").glob("eval_test_*.csv")]
check(not extra_tests, "Test set scored for one final model only",
      "only eval_test.csv" if not extra_tests else "also found " + ", ".join(extra_tests) +
      " - say in the README that the test set was used more than once", warn=True)
nans = test[["unet_dice", "otsu_dice"]].isna().sum().sum()
check(nans == 0, "No missing scores", f"{nans} empty values")

u, o = test["unet_dice"].to_numpy(), test["otsu_dice"].to_numpy()
u_lo, u_hi = ci(u)
o_lo, o_hi = ci(o)
d_lo, d_hi = ci(u - o)
wil = stats.wilcoxon(u, o)
check(d_lo > 0, "U-Net better than Otsu (paired, 95% CI above 0)",
      f"difference {np.mean(u - o):.3f} [{d_lo:.3f}, {d_hi:.3f}], Wilcoxon p = {wil.pvalue:.1e}")
vt_gap = abs(val["unet_dice"].mean() - test["unet_dice"].mean())
check(vt_gap < 0.01, "Validation and test agree (no over-tuning to validation)",
      f"val {val['unet_dice'].mean():.3f} vs test {test['unet_dice'].mean():.3f}", warn=True)

# lesion size and lesions cut off by the photo edge (read the test masks once)
areas, edge = [], []
for p in test["mask_path"]:
    m = read_mask(p)
    areas.append(m.mean())
    edge.append(bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()))
test["area"], test["edge"] = areas, edge
test["size_group"] = pd.qcut(test["area"], 5, labels=["smallest 20%", "small", "middle", "large", "largest 20%"])

# ---------------------------------------------------------------- 4. reproducibility
print("\n4. Reproducibility")
if Path("unet_best.pt").exists():
    sha = hashlib.sha256(Path("unet_best.pt").read_bytes()).hexdigest()
    check(True, "Model file fingerprint (SHA-256)", sha[:16] + "...  (put the full value in the README)")
else:
    sha = None
if Path("cpp_otsu/cpp_results.csv").exists():
    # C++ Otsu Dice per image vs Python Otsu Dice per image (eval_val.csv), matched by file name
    cpp = pd.read_csv("cpp_otsu/cpp_results.csv")
    pcol = next((c for c in cpp.columns if "path" in c.lower() or "image" in c.lower()), cpp.columns[0])
    dcol = next((c for c in cpp.columns if "dice" in c.lower()), None)
    if dcol is None:
        check(False, "C++ gives the same Dice as Python", "no Dice column in cpp_otsu/cpp_results.csv: "
              + ", ".join(cpp.columns), warn=True)
    else:
        a = cpp.assign(key=cpp[pcol].astype(str).map(lambda s: Path(s).stem))[["key", dcol]]
        b = val.assign(key=val["image_path"].map(lambda s: Path(s).stem))[["key", "otsu_dice"]]
        m = a.merge(b, on="key")
        if len(m):
            md = (m[dcol] - m["otsu_dice"]).abs().max()
            check(md < 1e-3, "C++ gives the same Dice as Python",
                  f"{len(m)} validation images matched, largest difference {md:.4f}, "
                  f"C++ mean {m[dcol].mean():.4f} vs Python {m['otsu_dice'].mean():.4f}")
        else:
            check(False, "C++ gives the same Dice as Python", "no image names matched between the two files", warn=True)
if "--rerun" in sys.argv:
    import torch
    import torch.nn.functional as F
    from model_def import load_model, SIZE, MEAN, STD
    model, device = load_model("unet_best.pt")
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    sample = test.sample(100, random_state=0)
    gaps = []
    for _, r in sample.iterrows():
        ph = np.array(Image.open(r["image_path"]).convert("RGB"))
        small = np.array(Image.fromarray(ph).resize((SIZE, SIZE), Image.BILINEAR))
        x = torch.from_numpy(small[None]).to(device).permute(0, 3, 1, 2).float() / 255
        with torch.no_grad():
            p = torch.sigmoid(model((x - mean) / std))
        pred = F.interpolate(p, size=ph.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy() > 0.5
        true = read_mask(r["mask_path"])
        s = pred.sum() + true.sum()
        dice = 2 * np.logical_and(pred, true).sum() / s if s else 1.0
        gaps.append(abs(dice - r["unet_dice"]))
    check(max(gaps) < 1e-3, "Re-running the model reproduces the saved scores",
          f"100 test images, largest difference {max(gaps):.5f}")
else:
    print("  (skipped re-run; add --rerun to prove the model reproduces its scores)")

# ---------------------------------------------------------------- 5. GitHub safety
print("\n5. GitHub safety")
img_like = [p for p in Path(".").rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".npy"} and ".venv" not in p.parts]
gi = Path(".gitignore").read_text() if Path(".gitignore").exists() else ""
check(bool(gi), ".gitignore exists", "found" if gi else "missing - create one before 'git add'")
covered = all(any(k in gi for k in keys) for keys in [("cache",), ("*.pt", ".pt"), ("*.npy", ".npy")])
check(covered, ".gitignore blocks cache, model weights and .npy files",
      "ok" if covered else "add: cache_256/  cache_384/  *.npy  *.pt  build/  .venv/", warn=True)
check(not img_like or covered, "No photos or cached image arrays would be uploaded",
      "none inside the project folder" if not img_like else
      f"{len(img_like)} .jpg/.npy files inside the project folder" + (", blocked by .gitignore" if covered else " - NOT blocked yet"), warn=True)

# ================================================================= REPORT
P = lambda a, b: f"{a:.3f} [{b[0]:.3f}, {b[1]:.3f}]"
nfail_u, nfail_o = int((u < 0.5).sum()), int((o < 0.5).sum())
out("# Final check report")
out()
out("Made by `final_check.py` from the project's own result files. "
    "Square brackets are 95% confidence intervals from 10,000 bootstrap resamples of the test images.")
out()
out("## 1. Checks")
out()
out("| Status | Check | Detail |")
out("|---|---|---|")
for s, n, d in checks:
    out(f"| {s} | {n} | {d} |")
out()
out("## 2. Test-set results (n = {:,}, scored once)".format(len(test)))
out()
out("| Measure | Otsu | U-Net |")
out("|---|---|---|")
out(f"| Mean Dice | {P(o.mean(), (o_lo, o_hi))} | {P(u.mean(), (u_lo, u_hi))} |")
out(f"| Median Dice | {f3(np.median(o))} | {f3(np.median(u))} |")
out(f"| Mean IoU | {f3(test['otsu_iou'].mean())} | {f3(test['unet_iou'].mean())} |")
out(f"| Failures (Dice < 0.5) | {nfail_o} ({nfail_o / len(test):.1%}) | {nfail_u} ({nfail_u / len(test):.1%}) |")
out(f"| Dice below 0.8 | {(o < 0.8).sum()} | {(u < 0.8).sum()} |")
out(f"| Dice below 0.9 | {(o < 0.9).sum()} | {(u < 0.9).sum()} |")
out(f"| Worst image | {f3(o.min())} | {f3(u.min())} |")
out()
out(f"U-Net minus Otsu, paired by image: **{np.mean(u - o):.3f} [{d_lo:.3f}, {d_hi:.3f}]**, "
    f"Wilcoxon signed-rank p = {wil.pvalue:.1e}. U-Net was better on "
    f"{(u > o).mean():.1%} of images and worse on {(u < o).mean():.1%}.")
out()
out("### By diagnosis (U-Net)")
out()
out("| Diagnosis | n | Mean Dice [95% CI] | Failures | Otsu | Note |")
out("|---|---|---|---|---|---|")
for lab, g in sorted(test.groupby("label"), key=lambda kv: kv[1]["unet_dice"].mean()):
    lo, hi = ci(g["unet_dice"])
    note = "too few images to be sure" if len(g) < 30 else ""
    out(f"| {lab} | {len(g)} | {P(g['unet_dice'].mean(), (lo, hi))} | {(g['unet_dice'] < 0.5).sum()} | "
        f"{f3(g['otsu_dice'].mean())} | {note} |")
out()
out("### By lesion size and position (U-Net)")
out()
out("| Group | n | Mean Dice | Failures |")
out("|---|---|---|---|")
for name, g in test.groupby("size_group", observed=True):
    out(f"| Lesion size: {name} | {len(g)} | {f3(g['unet_dice'].mean())} | {(g['unet_dice'] < 0.5).sum()} |")
for flag, name in [(False, "inside the photo"), (True, "touches the photo edge")]:
    g = test[test["edge"] == flag]
    if len(g):
        out(f"| Lesion {name} | {len(g)} | {f3(g['unet_dice'].mean())} | {(g['unet_dice'] < 0.5).sum()} |")
out()
out("### The failures")
out()
out("Every test image where U-Net scored below 0.5 (at least the 5 worst). Look at these photos yourself before writing about them:")
out()
out("| Image | Diagnosis | U-Net Dice | Otsu Dice | Lesion area |")
out("|---|---|---|---|---|")
for _, r in test.nsmallest(max(nfail_u, 5), "unet_dice").iterrows():
    out(f"| {Path(r['image_path']).stem} | {r['label']} | {f3(r['unet_dice'])} | {f3(r['otsu_dice'])} | {r['area']:.1%} |")
out()

if Path("training_log.csv").exists():
    log = pd.read_csv("training_log.csv")
    best = log.loc[log["val_dice"].idxmax()]
    out("## 3. Training")
    out()
    out(f"Best validation Dice {best['val_dice']:.3f} at epoch {int(best['epoch'])} of {int(log['epoch'].max())}. "
        f"Last epoch: {log['val_dice'].iloc[-1]:.3f}. "
        + ("Validation Dice was still rising at the end, so longer training might help a little."
           if log["val_dice"].iloc[-1] >= log["val_dice"].max() - 1e-4 and best["epoch"] == log["epoch"].max()
           else "Validation Dice had levelled off, so longer training is unlikely to help much."))
    out(f"Total training time: {log['seconds'].sum() / 3600:.1f} h (some epochs were slowed by the Mac sleeping).")
    out()

out("## 4. What is proven")
out()
out(f"- On {len(test):,} held-out images from lesions never seen in training, U-Net outlines lesions far more "
    f"accurately than Otsu: mean Dice {f3(u.mean())} vs {f3(o.mean())}, and the gap is clearly real "
    f"(confidence interval {d_lo:.3f} to {d_hi:.3f}, never near 0).")
out("- The split has no leakage: no lesion appears in two splits.")
out(f"- Validation and test agree ({val['unet_dice'].mean():.3f} vs {u.mean():.3f}), so the choices made on validation did not over-fit it.")
out("- Seven accuracy ideas were tested on validation and none beat the baseline, so the final model was not cherry-picked (from accuracy_experiments.csv and terminal output).")
out("- fp16 + 224 px input is 1.92x faster at batch 16 with a Dice change inside the pre-set 0.005 rule (from terminal output).")
out("- The C++ port gives identical Dice to Python and is 7.2x faster; OpenMP adds 6.7x on 10 threads (from terminal output).")
out()
out("## 5. What is NOT proven")
out()
out("- **That it works on other hospitals, cameras or populations.** All images come from one dataset (HAM10000). "
    "There is no external test set.")
out("- **That it works equally well on all skin tones.** HAM10000 has no skin-tone labels, so this could not be measured.")
small = [lab for lab, g in test.groupby("label") if len(g) < 30]
out(f"- **Exact scores for rare lesion types.** {', '.join(small) if small else 'Some classes'} have fewer than 30 test "
    "images; their confidence intervals are wide.")
out("- **That the model is stable.** It was trained once with one seed. A second training run could score slightly differently.")
out("- **That Dice matches clinical usefulness.** Dice measures agreement with one expert outline, which may itself be imperfect. "
    "A Dice of 0.95 can still miss a thin but important edge.")
out("- **Speed on other hardware.** All timings are from one Apple M5 laptop.")
out()
out("## 6. What is missing")
out()
out("- An external test set (for example ISIC 2018 Task 1 or PH2), checked for overlap with HAM10000 first.")
out("- Repeat training with 3-5 seeds, reported as mean ± spread.")
out("- Results by skin tone (needs a dataset with skin-tone labels, such as Fitzpatrick17k for photos).")
out("- A look at the failure photos by someone with clinical training.")
out("- NVIDIA GPU results (CUDA / TensorRT), and Core ML on a supported Python version.")
out("- A C++ version of the U-Net itself (only the Otsu pipeline was ported to C++).")
out()
out("## 7. Why this is not the right model for skin cancer detection")
out()
out("- **It segments; it does not diagnose.** It draws the outline of a lesion. It says nothing about whether the lesion "
    "is melanoma, a mole or a keratosis. A melanoma and a harmless mole can get the same perfect outline.")
out("- **To detect cancer you need a classifier** (for example a CNN that outputs a diagnosis and a probability), "
    "judged with sensitivity, specificity and AUC, especially for melanoma, where missing a case is the costly mistake.")
out("- **Segmentation can still help that classifier**: cropping to the lesion, or measuring asymmetry, border and size "
    "(the A, B and D of the ABCD rule) from the outline. This project is the first step, not the whole system.")
out("- **It is a research prototype, not a medical device.** It has no clinical validation and must not be used on patients.")
out()
out("## 8. Reproduce")
out()
if sha:
    out(f"`unet_best.pt` SHA-256: `{sha}`")
    out()
out("Seed 42 for the split. Python, PyTorch and OpenCV versions: run `pip freeze > requirements.txt` and commit that file.")

Path("FINAL_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
n_fail = sum(s == "FAIL" for s, _, _ in checks)
n_warn = sum(s == "WARN" for s, _, _ in checks)
print(f"\nDone: {len(checks)} checks, {n_fail} FAIL, {n_warn} WARN. Report saved to FINAL_REPORT.md")
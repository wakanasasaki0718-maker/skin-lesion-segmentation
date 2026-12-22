"""
Make every figure for the project (for the README / portfolio).

Run from the skin-segmentation folder:
    python make_figures.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT = Path("figures")
OUT.mkdir(exist_ok=True)
PDF = PdfPages(OUT / "all_figures.pdf")   # one figure per page

# ----------------------------------------------------------------- style
# Colour-blind-checked categorical palette, used in this fixed order.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, LIGHT = "#8c8c8c", "#d9d9d9"
GOOD, BAD = "#0aac23", "#dc3c3d"          # status colours: always with a text label
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6,
})
CLASS_ORDER = ["Nevus", "Melanoma, NOS", "Pigmented benign keratosis", "Basal cell carcinoma",
               "Squamous cell carcinoma, NOS", "Solar or actinic keratosis", "Dermatofibroma", "unknown"]
SHORT = {"Nevus": "Nevus", "Melanoma, NOS": "Melanoma", "Pigmented benign keratosis": "Pigm. benign keratosis",
         "Basal cell carcinoma": "Basal cell carcinoma", "Squamous cell carcinoma, NOS": "Squamous cell carc.",
         "Solar or actinic keratosis": "Actinic keratosis", "Dermatofibroma": "Dermatofibroma",
         "unknown": "Unknown"}
made = []


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    PDF.savefig(fig, bbox_inches="tight", facecolor="white")     # its own page in the PDF
    plt.close(fig)
    made.append(name)
    print("  saved", OUT / name)


def need(*files):
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        print("  SKIPPED (missing:", ", ".join(missing) + ")")
    return not missing


def bar_labels(ax, bars, fmt="{:.3f}", inside=False):
    for b in bars:
        w = b.get_width()
        ax.text(w + (0.005 if not inside else -0.005), b.get_y() + b.get_height() / 2, fmt.format(w),
                va="center", ha="left" if not inside else "right", fontsize=8, color=TEXT)


# ======================================================================= 01 data
print("01 dataset")
if need("split.csv"):
    df = pd.read_csv("split.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 2.4], "wspace": 0.55})
    counts = df["split"].value_counts().reindex(["train", "val", "test"])
    b = ax[0].bar(["Train", "Validation", "Test"], counts.values, color=BLUE, width=0.6)
    for r, v in zip(b, counts.values):
        ax[0].text(r.get_x() + r.get_width() / 2, v + 80, f"{v:,}\n({100 * v / len(df):.0f}%)",
                   ha="center", fontsize=9, color=TEXT)
    ax[0].set_ylim(0, counts.max() * 1.2); ax[0].set_ylabel("images")
    ax[0].set_title(f"Split of {len(df):,} images (grouped by lesion)")
    pct = pd.crosstab(df["label"], df["split"], normalize="columns").reindex(CLASS_ORDER) * 100
    y = np.arange(len(CLASS_ORDER)); h = 0.26
    for k, (s, c, lab) in enumerate([("train", BLUE, "Train"), ("val", ORANGE, "Validation"),
                                     ("test", AQUA, "Test")]):
        ax[1].barh(y + (k - 1) * h, pct[s].values, height=h - 0.03, color=c, label=lab)
    for i, v in enumerate(pct["train"].values):
        ax[1].text(v + 0.8, i - h, f"{v:.1f}%", va="center", fontsize=8, color=TEXT)
    ax[1].set_yticks(y); ax[1].set_yticklabels([SHORT[c] for c in CLASS_ORDER]); ax[1].invert_yaxis()
    ax[1].set_xlabel("% of images in each split"); ax[1].legend(loc="lower right")
    ax[1].set_title("Diagnosis mix is the same in every split (stratified)")
    save(fig, "fig01_dataset.png")

# =================================================================== 02 training
print("02 training curves")
runs = [("training_log.csv", "256 px (final model)", BLUE),
        ("training_log_coloraug.csv", "256 px + colour augmentation", ORANGE),
        ("training_log_384.csv", "384 px", AQUA)]
runs = [r for r in runs if Path(r[0]).exists()]
if runs:
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for f, lab, c in runs:
        h = pd.read_csv(f)
        ax[0].plot(h.epoch, h.train_loss, "-o", color=c, ms=3, label=lab)
        ax[1].plot(h.epoch, h.val_dice, "-o", color=c, ms=3, label=f"{lab}: best {h.val_dice.max():.3f}")
        ax[2].plot(h.epoch, h.seconds / 60, "-o", color=c, ms=3, label=lab)
    ax[0].set_title("Training loss (lower = better)"); ax[0].set_ylabel("BCE + Dice loss")
    ax[1].set_title("Validation Dice during training"); ax[1].set_ylabel("Dice (256 or 384 px)")
    ax[1].set_ylim(0.88, 0.96)
    ax[2].set_title("Minutes per epoch (Apple M5 GPU)"); ax[2].set_ylabel("minutes")
    ax[2].text(0.02, 0.95, "spikes = Mac asleep / paused\n(fixed with caffeinate -i)", transform=ax[2].transAxes,
               fontsize=8, color=TEXT2, va="top")
    for a in ax:
        a.set_xlabel("epoch")
    ax[1].legend(loc="lower right", fontsize=8)
    save(fig, "fig02_training_curves.png")
else:
    print("  SKIPPED (no training_log*.csv)")

# ============================================================ 03 Otsu vs U-Net
print("03 Otsu vs U-Net (test)")
if need("eval_test.csv"):
    t = pd.read_csv("eval_test.csv")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    per = t.groupby("label").agg(n=("unet_dice", "size"), otsu=("otsu_dice", "mean"),
                                 unet=("unet_dice", "mean")).reindex(CLASS_ORDER)
    y = np.arange(len(per)); h = 0.38
    bo = ax[0].barh(y + h / 2, per.otsu, height=h - 0.04, color=ORANGE, label="Otsu (no training)")
    bu = ax[0].barh(y - h / 2, per.unet, height=h - 0.04, color=BLUE, label="U-Net")
    bar_labels(ax[0], bo); bar_labels(ax[0], bu)
    ax[0].set_yticks(y); ax[0].set_yticklabels([f"{SHORT[c]} (n={n})" for c, n in zip(per.index, per.n)])
    ax[0].invert_yaxis(); ax[0].set_xlim(0, 1.12); ax[0].set_xlabel("mean Dice")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2); ax[0].set_title("Test set: mean Dice by diagnosis")
    bins = np.linspace(0, 1, 41)
    ax[1].hist(t.otsu_dice, bins=bins, color=ORANGE, alpha=0.75, label=f"Otsu  mean {t.otsu_dice.mean():.3f}")
    ax[1].hist(t.unet_dice, bins=bins, color=BLUE, alpha=0.75, label=f"U-Net mean {t.unet_dice.mean():.3f}")
    ax[1].axvline(0.5, color=GREY, ls="--", lw=1)
    ax[1].set_yscale("log")
    ax[1].text(0.49, 0.03, "failure line\n(Dice < 0.5)", ha="right", va="bottom", fontsize=8, color=TEXT2,
               transform=ax[1].get_xaxis_transform()); ax[1].set_xlabel("Dice per image"); ax[1].set_ylabel("images (log scale)")
    ax[1].set_title(f"Test set, {len(t):,} images: failures {int((t.otsu_dice < .5).sum())} -> "
                    f"{int((t.unet_dice < .5).sum())}")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    save(fig, "fig03_otsu_vs_unet_test.png")

    # 04 per-image scatter
    print("04 per-image scatter")
    fig, ax = plt.subplots(figsize=(6, 5.6))
    other = t[t.label != "Basal cell carcinoma"]; bcc = t[t.label == "Basal cell carcinoma"]
    ax.scatter(other.otsu_dice, other.unet_dice, s=10, color=BLUE, alpha=0.35, edgecolor="none",
               label=f"Other diagnoses (n={len(other)})")
    ax.scatter(bcc.otsu_dice, bcc.unet_dice, s=26, color=ORANGE, edgecolor="white", lw=0.6,
               label=f"Basal cell carcinoma (n={len(bcc)})")
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
    ax.text(0.62, 0.55, "same score", rotation=42, fontsize=8, color=TEXT2)
    ax.text(0.03, 0.97, "above the line =\nU-Net better", transform=ax.transAxes, va="top", fontsize=8, color=TEXT2)
    ax.set_xlabel("Otsu Dice"); ax.set_ylabel("U-Net Dice"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.set_title("Every test image: U-Net vs Otsu"); ax.legend(loc="lower right", fontsize=8)
    save(fig, "fig04_scatter_test.png")

    # 05 distribution per class
    print("05 U-Net Dice spread per diagnosis")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    order = t.groupby("label").unet_dice.median().sort_values().index
    data = [t.loc[t.label == c, "unet_dice"] for c in order]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(marker="o", markersize=3, markerfacecolor=BLUE, markeredgecolor="none", alpha=0.5),
                    medianprops=dict(color=TEXT, lw=1.5), boxprops=dict(facecolor="#cfe2f8", edgecolor=BLUE),
                    whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
    ax.set_yticks(range(1, len(order) + 1))
    ax.set_yticklabels([f"{SHORT[c]} (n={len(d)})" for c, d in zip(order, data)])
    ax.set_xlabel("U-Net Dice per image (test)"); ax.set_xlim(-0.02, 1.02)
    ax.set_title("Spread of U-Net scores: the low-contrast lesions have the long tails")
    save(fig, "fig05_unet_spread_by_class.png")

# ================================================================ 06 val vs test
print("06 validation vs test")
if need("eval_val.csv", "eval_test.csv"):
    v = pd.read_csv("eval_val.csv").groupby("label").unet_dice.mean().reindex(CLASS_ORDER)
    te = pd.read_csv("eval_test.csv").groupby("label").unet_dice.mean().reindex(CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    y = np.arange(len(CLASS_ORDER)); h = 0.38
    b1 = ax.barh(y - h / 2, v.values, height=h - 0.04, color=BLUE, label="Validation (used to choose settings)")
    b2 = ax.barh(y + h / 2, te.values, height=h - 0.04, color=AQUA, label="Test (used once)")
    bar_labels(ax, b1); bar_labels(ax, b2)
    ax.set_yticks(y); ax.set_yticklabels([SHORT[c] for c in CLASS_ORDER]); ax.invert_yaxis()
    ax.set_xlim(0.8, 1.0); ax.set_xlabel("U-Net mean Dice")
    ax.set_title("No overfitting to validation: overall 0.949 on both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8)
    save(fig, "fig06_val_vs_test.png")

# ===================================================== 07 post-processing experiments
print("07 threshold / TTA / largest blob")
if need("accuracy_experiments.csv"):
    a = pd.read_csv("accuracy_experiments.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for m, c, lab in [("none", BLUE, "no TTA"), ("flip4", ORANGE, "TTA 4 flips"), ("d4", AQUA, "TTA 8 (flips+turns)")]:
        g = a[(a.TTA == m) & (a.largest_blob == "no")].sort_values("threshold")
        ax[0].plot(g.threshold, g.mean_dice, "-o", ms=4, color=c, label=lab)
    ax[0].axvline(0.5, color=GREY, ls="--", lw=1); ax[0].set_xlabel("probability threshold")
    ax[0].set_ylabel("mean Dice (validation)"); ax[0].set_title("Threshold & TTA: flat near 0.5")
    ax[0].legend(fontsize=8, loc="lower left")
    g = a[(a.TTA == "none") & (a.largest_blob == "no")].sort_values("threshold")
    ax[1].plot(g.threshold, g.BCC, "-o", ms=4, color=BLUE, label="Basal cell carcinoma")
    ax[1].plot(g.threshold, g.actinic_ker, "-o", ms=4, color=ORANGE, label="Actinic keratosis")
    ax[1].axvline(0.5, color=GREY, ls="--", lw=1); ax[1].set_xlabel("probability threshold")
    ax[1].set_ylabel("mean Dice"); ax[1].set_title("Weak classes want opposite thresholds")
    ax[1].legend(fontsize=8, loc="lower left")
    base = a[(a.threshold == 0.5) & (a.largest_blob == "no")].set_index("TTA").reindex(["none", "flip4", "d4"])
    bars = ax[2].bar(["no TTA", "4 flips", "8 flips+turns"], base.model_ms_per_image, color=[BLUE, ORANGE, AQUA], width=0.6)
    for b_, (ms_, d_) in zip(bars, zip(base.model_ms_per_image, base.mean_dice)):
        ax[2].text(b_.get_x() + b_.get_width() / 2, ms_ + 0.6, f"{ms_:.1f} ms\nDice {d_:.3f}", ha="center", fontsize=8)
    ax[2].set_ylabel("model ms per image (batch 16)"); ax[2].set_ylim(0, base.model_ms_per_image.max() * 1.3)
    ax[2].set_title("TTA: +0.002 Dice for 4-7x the time (rejected)")
    save(fig, "fig07_postprocessing.png")

# ===================================================== 08 retrained model variants
print("08 model variants")
variants = [("eval_val.csv", "256 px (final)", BLUE), ("eval_val_unet_coloraug.csv", "+ colour augmentation", ORANGE),
            ("eval_val_unet_384.csv", "384 px", AQUA)]
variants = [x for x in variants if Path(x[0]).exists()]
if len(variants) > 1:
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [2, 1]})
    k = len(variants); h = 0.8 / k; y = np.arange(len(CLASS_ORDER))
    summ = []
    for i, (f, lab, c) in enumerate(variants):
        e = pd.read_csv(f)
        m = e.groupby("label").unet_dice.mean().reindex(CLASS_ORDER)
        ax[0].barh(y + (i - (k - 1) / 2) * h, m.values, height=h - 0.03, color=c, label=lab)
        summ.append((lab, c, e.unet_dice.mean(), int((e.unet_dice < 0.5).sum())))
    ax[0].set_yticks(y); ax[0].set_yticklabels([SHORT[c] for c in CLASS_ORDER]); ax[0].invert_yaxis()
    ax[0].set_xlim(0.84, 0.98); ax[0].set_xlabel("mean Dice (validation)")
    ax[0].set_title("Retraining experiments: no class improved meaningfully")
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    labs = [s[0] for s in summ]
    bars = ax[1].bar(labs, [s[3] for s in summ], color=[s[1] for s in summ], width=0.6)
    for b_, s in zip(bars, summ):
        ax[1].text(b_.get_x() + b_.get_width() / 2, s[3] + 0.1, f"{s[3]} failures\nmean {s[2]:.3f}", ha="center", fontsize=8)
    ax[1].set_ylabel("images with Dice < 0.5"); ax[1].set_ylim(0, max(s[3] for s in summ) * 1.5 + 1)
    ax[1].set_title("Failures (validation, 1,500 images)"); ax[1].tick_params(axis="x", labelsize=8)
    save(fig, "fig08_model_variants.png")
else:
    print("  SKIPPED (need eval_val.csv and at least one of eval_val_unet_coloraug.csv / eval_val_unet_384.csv)")

# ======================================================= 09 time profile (+ Amdahl)
print("09 where the time goes")
# FROM TERMINAL OUTPUT: profile_pipeline.py (batch 1, fp32) and profile_compare.py
stages = ["Load", "Resize", "To GPU", "U-Net model", "Post-process"]
prof = [0.95, 0.69, 0.81, 8.11, 0.42]
prof_pct = [8.5, 6.2, 7.2, 72.8, 3.8]       # as printed (median of the total = 11.15 ms)
comp = {"A  fp32 256": [0.79, 0.69, 0.44, 7.80, 0.25],
        "B  fp16 256": [0.63, 0.68, 0.48, 7.09, 0.27],
        "C  fp16 224": [0.59, 0.61, 0.41, 6.47, 0.25]}
STAGE_COL = [BLUE, ORANGE, AQUA, "#6a4ce2", "#f2a600"]
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
y = np.arange(len(stages))
bars = ax[0].barh(y, prof, color=[LIGHT, LIGHT, LIGHT, BLUE, LIGHT], height=0.6)
for b_, v_, p_ in zip(bars, prof, prof_pct):
    ax[0].text(v_ + 0.1, b_.get_y() + b_.get_height() / 2, f"{v_:.2f} ms ({p_:.0f}%)",
               va="center", fontsize=8)
ax[0].set_yticks(y); ax[0].set_yticklabels(stages); ax[0].invert_yaxis(); ax[0].set_xlim(0, 10.5)
ax[0].set_xlabel("ms per image (median of 100, batch 1)")
ax[0].set_title("U-Net pipeline 11.15 ms: the model is the bottleneck (Otsu on CPU: 9.15 ms)")
left = np.zeros(3); names = list(comp)
for j, s in enumerate(stages):
    vals = np.array([comp[n][j] for n in names])
    ax[1].barh(names, vals, left=left, color=STAGE_COL[j], height=0.55, edgecolor="white", linewidth=2, label=s)
    left += vals
for i, n in enumerate(names):
    ax[1].text(left[i] + 0.1, i, f"{left[i]:.2f} ms", va="center", fontsize=8)
ax[1].invert_yaxis(); ax[1].set_xlim(0, 11.5); ax[1].set_xlabel("ms per image (batch 1)")
ax[1].set_title("fp16 at batch 1: model still ~78% (Amdahl: 1.09x / 1.20x overall)")
ax[1].legend(ncol=5, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.18))
save(fig, "fig09_time_profile.png")

# ===================================================== 10 speed vs accuracy (batch 16)
print("10 speed vs accuracy")
if need("speed_experiments.csv"):
    s = pd.read_csv("speed_experiments.csv").dropna(subset=["mean_dice"])
    s = s[~s.setting.str.startswith("batch") & (s.setting != "precision bf16")]   # bf16 = same point as fp16
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    for k_, a_ in enumerate(ax):
        for _, r in s.iterrows():
            acc = r.accepted
            c = GREY if acc == "baseline" else (GOOD if acc == "yes" else BAD)
            mk = "s" if acc == "baseline" else ("o" if acc == "yes" else "X")
            a_.scatter(r.ms_per_image, r.mean_dice, s=60, color=c, marker=mk, edgecolor="white", lw=0.8, zorder=3)
            name_ = (r.setting.replace("precision ", "").replace("resolution ", "").replace("layout ", "")
                     .replace("fp16", "fp16 (= bf16)"))
            if k_ == 0 and r.mean_dice > 0.93 and acc != "baseline":
                continue          # left panel: label only the far-off points; the zoom labels the rest
            a_.annotate(name_ + (" px" if name_.isdigit() else ""), (r.ms_per_image, r.mean_dice),
                        xytext=(5, 4), textcoords="offset points", fontsize=8)
        base = s[s.accepted == "baseline"].iloc[0]
        a_.axhline(base.mean_dice - 0.005, color=GREY, ls="--", lw=1)
        a_.set_xlabel("model ms per image (batch 16)  <- faster")
    ax[0].set_ylabel("mean Dice (validation)"); ax[0].set_title("Smaller inputs collapse (model trained at 256 px)")
    ax[1].set_ylim(base.mean_dice - 0.012, base.mean_dice + 0.003)
    ax[1].set_title("Zoom: accepted (o, green) vs rejected (x, red)")
    ax[1].text(ax[1].get_xlim()[0], base.mean_dice - 0.0048, " accept line: Dice drop < 0.005", fontsize=8, color=TEXT2)
    save(fig, "fig10_speed_vs_accuracy.png")

# ============================================================== 11 batch sweep
print("11 batch-size sweep")
if need("batch_sweep.csv"):
    b = pd.read_csv("batch_sweep.csv")
    w = b.pivot(index="batch", columns="precision", values="ms_per_image")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(w.index, w["float32"], "-o", color=BLUE, label="fp32")
    ax[0].plot(w.index, w["float16"], "-o", color=ORANGE, label="fp16")
    for p, c in [("float32", BLUE), ("float16", ORANGE)]:
        ax[0].annotate(f"{w[p].iloc[-1]:.2f}", (w.index[-1], w[p].iloc[-1]), xytext=(6, 0),
                       textcoords="offset points", fontsize=8, va="center")
    ax[0].set_xscale("log", base=2); ax[0].set_xticks(w.index); ax[0].set_xticklabels(w.index)
    ax[0].set_xlabel("batch size"); ax[0].set_ylabel("model ms per image"); ax[0].legend()
    ax[0].set_title("Bigger batches share a fixed per-call cost")
    sp = w["float32"] / w["float16"]
    ax[1].plot(w.index, sp, "-o", color=BLUE)
    for x_, v_ in zip(w.index, sp):
        ax[1].annotate(f"{v_:.2f}x", (x_, v_), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    ax[1].axhline(1, color=GREY, lw=1, ls="--")
    ax[1].set_xscale("log", base=2); ax[1].set_xticks(w.index); ax[1].set_xticklabels(w.index)
    ax[1].set_xlabel("batch size"); ax[1].set_ylabel("fp32 time / fp16 time"); ax[1].set_ylim(0.8, 1.8)
    ax[1].set_title("Hypothesis confirmed: fp16 only pays off at larger batches")
    save(fig, "fig11_batch_sweep.png")

# ============================================================ 12 torch.compile
print("12 kernel fusion / compile (batch 1)")
# FROM TERMINAL OUTPUT: fusion_test.py, run 1 and run 2 (speed-up vs eager fp32)
variants12 = ["eager fp16", "compile fp32", "compile fp16"]
run1, run2 = [1.066, 1.097, 1.309], [1.047, 0.952, 1.226]
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(3); wdt = 0.36
b1 = ax.bar(x - wdt / 2, run1, wdt - 0.03, color=BLUE, label="run 1")
b2 = ax.bar(x + wdt / 2, run2, wdt - 0.03, color=ORANGE, label="run 2")
for bb in list(b1) + list(b2):
    ax.text(bb.get_x() + bb.get_width() / 2, bb.get_height() + 0.01, f"{bb.get_height():.2f}x", ha="center", fontsize=8)
ax.axhline(1, color=GREY, lw=1, ls="--")
ax.set_xticks(x); ax.set_xticklabels(variants12); ax.set_ylim(0.8, 1.45)
ax.set_ylabel("speed-up vs eager fp32 (dashed = 1.0)"); ax.legend(loc="upper left")
ax.set_title("Only compile + fp16 was faster in both runs (Dice unchanged)")
save(fig, "fig12_compile.png")

# ============================================================== 13 C++ vs Python
print("13 C++ vs Python")
# FROM TERMINAL OUTPUT: compare_cpp_python.py, average of the two runs
st = ["Load JPEG", "Greyscale", "Gaussian blur", "Otsu threshold", "Largest region + holes"]
py = [(1.387 + 1.281) / 2, (2.157 + 2.148) / 2, (3.872 + 3.836) / 2, (3.067 + 2.992) / 2, (9.284 + 9.234) / 2]
cc = [(1.084 + 1.071) / 2, 0.089, 0.557, (0.469 + 0.468) / 2, (0.466 + 0.469) / 2]
fig, ax = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [2, 1]})
y = np.arange(len(st)); h = 0.38
ax[0].barh(y - h / 2, py, h - 0.04, color=ORANGE, label="Python (NumPy / scikit-image / SciPy)")
ax[0].barh(y + h / 2, cc, h - 0.04, color=BLUE, label="C++ (OpenCV + hand-written)")
for i in range(len(st)):
    ax[0].text(max(py[i], cc[i]) + 0.15, i, f"{py[i] / cc[i]:.1f}x faster", va="center", fontsize=8)
ax[0].set_yticks(y); ax[0].set_yticklabels(st); ax[0].invert_yaxis(); ax[0].set_xlim(0, 12)
ax[0].set_xlabel("ms per image (median, single thread)")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
ax[0].set_title("Same results on all 1,500 images (max Dice difference 0.0000)")
tot_py, tot_cc = (19.760 + 19.461) / 2, (2.717 + 2.694) / 2
bb = ax[1].bar(["Python", "C++"], [tot_py, tot_cc], color=[ORANGE, BLUE], width=0.55)
for b_, v_ in zip(bb, [tot_py, tot_cc]):
    ax[1].text(b_.get_x() + b_.get_width() / 2, v_ + 0.4, f"{v_:.1f} ms", ha="center", fontsize=9)
ax[1].set_ylabel("ms per image"); ax[1].set_ylim(0, tot_py * 1.2)
ax[1].set_title(f"Total: {tot_py / tot_cc:.1f}x faster (2 runs)")
save(fig, "fig13_cpp_vs_python.png")

# ================================================================== 14 OpenMP
print("14 OpenMP scaling")
# FROM TERMINAL OUTPUT: otsu_parallel, seconds for 1,500 images
threads = np.array([1, 2, 4, 6, 8, 10])
runs14 = {"run A (just after training)": [7.557, 3.302, 1.620, 1.029, 0.833, 0.730],
          "run B": [3.855, 1.623, 0.873, 0.664, 0.619, 0.488],
          "run C": [3.233, 1.655, 0.843, 0.660, 0.545, 0.486],
          "run D": [3.247, 1.663, 0.848, 0.653, 0.543, 0.475]}
stable = np.mean([runs14["run C"], runs14["run D"]], axis=0)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.4))
ax[0].axvspan(4.2, 10.4, color="#f3f3f3", zorder=0)
ax[0].text(7.3, 10.6, "threads on efficiency cores", ha="center", fontsize=8, color=TEXT2)
ax[0].text(2.5, 10.6, "performance cores", ha="center", fontsize=8, color=TEXT2)
ax[0].plot(threads, threads, "--", color=GREY, lw=1, label="perfect scaling")
for name in ["run A (just after training)", "run B"]:
    sp_ = runs14[name][0] / np.array(runs14[name])
    ax[0].plot(threads, sp_, "-o", color=LIGHT, ms=3, lw=1.2)
    ax[0].annotate(name.split(" (")[0] + (" (slow baseline)"), (threads[-1], sp_[-1]), xytext=(4, 0),
                   textcoords="offset points", fontsize=7, color=TEXT2, va="center")
sp = stable[0] / stable
ax[0].plot(threads, sp, "-o", color=BLUE, label="stable runs C+D (mean)")
for x_, v_ in zip(threads, sp):
    if x_ > 1:
        ax[0].annotate(f"{v_:.1f}x", (x_, v_), xytext=(10, -12), textcoords="offset points", ha="center", fontsize=8, color=BLUE)
ax[0].set_xlabel("threads"); ax[0].set_ylabel("speed-up vs 1 thread"); ax[0].set_xticks(threads)
ax[0].set_xlim(0.5, 12.5); ax[0].set_ylim(0, 11.2); ax[0].legend(loc="center left", fontsize=8)
ax[0].set_title("Near-perfect up to 4 performance cores, then slower gains")
eff = 100 * sp / threads
bars = ax[1].bar([str(t_) for t_ in threads], eff, color=[BLUE] * 3 + [AQUA] * 3, width=0.6)
for b_, e_ in zip(bars, eff):
    ax[1].text(b_.get_x() + b_.get_width() / 2, e_ + 1.5, f"{e_:.0f}%", ha="center", fontsize=8)
ax[1].axhline(100, color=GREY, ls="--", lw=1); ax[1].set_ylim(0, 115)
ax[1].set_xlabel("threads"); ax[1].set_ylabel("efficiency = speed-up / threads")
ax[1].set_title(f"Stable runs: {1500 / stable[-1]:,.0f} images/s at 10 threads, Dice identical")
save(fig, "fig14_openmp_scaling.png")

# ================================================================ 00 overview
print("00 overview")
if Path("eval_test.csv").exists() and Path("batch_sweep.csv").exists():
    t = pd.read_csv("eval_test.csv"); b = pd.read_csv("batch_sweep.csv")
    w = b.pivot(index="batch", columns="precision", values="ms_per_image")
    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    vals = [t.otsu_dice.mean(), t.unet_dice.mean()]
    bb = ax[0].bar(["Otsu", "U-Net"], vals, color=[ORANGE, BLUE], width=0.55)
    for b_, v_ in zip(bb, vals):
        ax[0].text(b_.get_x() + b_.get_width() / 2, v_ + 0.02, f"{v_:.3f}", ha="center", fontsize=10, weight="bold")
    ax[0].set_ylim(0, 1.1); ax[0].set_ylabel("mean Dice"); ax[0].set_title("1. Accuracy (test, 1,501 images)")
    ax[1].plot(w.index, w["float32"] / w["float16"], "-o", color=BLUE)
    ax[1].axhline(1, color=GREY, ls="--", lw=1); ax[1].set_xscale("log", base=2)
    ax[1].set_xticks(w.index); ax[1].set_xticklabels(w.index); ax[1].set_xlabel("batch size")
    ax[1].set_ylabel("fp16 speed-up"); ax[1].set_title("2. GPU: fp16 needs batching")
    bb = ax[2].bar(["Python", "C++"], [tot_py, tot_cc], color=[ORANGE, BLUE], width=0.55)
    for b_, v_ in zip(bb, [tot_py, tot_cc]):
        ax[2].text(b_.get_x() + b_.get_width() / 2, v_ + 0.4, f"{v_:.1f} ms", ha="center", fontsize=10, weight="bold")
    ax[2].set_ylim(0, tot_py * 1.2); ax[2].set_ylabel("ms per image")
    ax[2].set_title(f"3. C++ port: {tot_py / tot_cc:.1f}x, identical results")
    ax[3].plot(threads, threads, "--", color=GREY, lw=1)
    ax[3].text(9.8, 9.2, "perfect", fontsize=8, color=TEXT2, ha="right")
    ax[3].plot(threads, sp, "-o", color=BLUE)
    ax[3].set_xticks(threads); ax[3].set_xlabel("threads"); ax[3].set_ylabel("speed-up")
    ax[3].set_title(f"4. OpenMP: {sp[-1]:.1f}x on 10 threads")
    fig.suptitle("Skin-lesion segmentation: accuracy and speed at a glance", fontsize=13, weight="bold", y=1.04)
    save(fig, "fig00_overview.png")

PDF.close()
print(f"\nDone: {len(made)} figures in {OUT.resolve()}")
print("Each figure is its own PNG file, and figures/all_figures.pdf has one figure per page.")

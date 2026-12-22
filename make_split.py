"""
Split the images into 70% training / 15% validation / 15% testing.

It does NOT copy or move any images. It writes one table, split.csv:
    image_path, mask_path, label, group, split
(split is "train", "val" or "test"). Later scripts read this file, so every
experiment uses exactly the same split.

Two protections against "cheating" (data leakage):
  1. STRATIFY: if a label column is given (e.g. diagnosis), each split keeps
     roughly the same proportion of each class.
  2. GROUP: if a group column is given (e.g. lesion_id or patient_id), all
     photos of the same lesion/patient go into the SAME split. Otherwise the
     model could be tested on a near-copy of a photo it trained on.
"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, GroupShuffleSplit

# ============================ SETTINGS (edit these) ============================
DATA = "/Users/wakana/Downloads/Skin lesion database"
IMAGE_DIR = DATA + "/ISIC-images"                             # the 10,015 photos
MASK_DIR = DATA + "/HAM10000_segmentations_lesion_tschandl"  # the 10,015 masks
MASK_SUFFIX = "_segmentation.png"  # ISIC_0024306.jpg -> ISIC_0024306_segmentation.png
LABEL_CSV = IMAGE_DIR + "/metadata.csv"
ID_COLUMN = "isic_id"       # column in the CSV with the image name
# The script picks the label and group columns automatically (first one found):
LABEL_CHOICES = ["diagnosis_3", "diagnosis_2", "dx", "diagnosis_1"]  # class / diagnosis
GROUP_CHOICES = ["lesion_id", "patient_id"]                           # same lesion -> same split
SEED = 42                   # fixed random seed -> same split every time you run it
OUTPUT = "split.csv"
# ===============================================================================

image_types = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
images = sorted(p for p in Path(IMAGE_DIR).iterdir() if p.suffix.lower() in image_types)
df = pd.DataFrame({"image_path": [str(p) for p in images],
                   "image_id": [p.stem for p in images]})
print("Images found:", len(df))

# ---- attach masks (only keep images that have a mask) ----
if MASK_DIR:
    df["mask_path"] = [str(Path(MASK_DIR) / (i + MASK_SUFFIX)) for i in df["image_id"]]
    has_mask = df["mask_path"].map(lambda p: Path(p).exists())
    print("Images with a matching mask:", has_mask.sum(), "| without:", (~has_mask).sum())
    df = df[has_mask].reset_index(drop=True)
else:
    df["mask_path"] = ""

# ---- attach label and group from the CSV ----
df["label"], df["group"] = "", df["image_id"]  # default: each image is its own group
LABEL_COLUMN = GROUP_COLUMN = None
if LABEL_CSV:
    meta = pd.read_csv(LABEL_CSV).rename(columns={ID_COLUMN: "image_id"})
    print("CSV columns:", list(meta.columns))
    LABEL_COLUMN = next((c for c in LABEL_CHOICES if c in meta.columns), None)
    GROUP_COLUMN = next((c for c in GROUP_CHOICES if c in meta.columns), None)
    print("Using label column:", LABEL_COLUMN, "| group column:", GROUP_COLUMN)
    for c in (LABEL_COLUMN, GROUP_COLUMN):
        if c:  # empty cells -> "unknown" (or the image's own id for groups)
            meta[c] = meta[c].fillna("unknown") if c == LABEL_COLUMN else meta[c].fillna(meta["image_id"])
    keep = ["image_id"] + [c for c in (LABEL_COLUMN, GROUP_COLUMN) if c]
    df = df.drop(columns=["label", "group"]).merge(meta[keep], on="image_id", how="inner")
    df["label"] = df[LABEL_COLUMN] if LABEL_COLUMN else ""
    df["group"] = df[GROUP_COLUMN] if GROUP_COLUMN else df["image_id"]
    print("Images matched to the CSV:", len(df))

stratify = bool(LABEL_CSV) and LABEL_COLUMN is not None
grouped = df["group"].nunique() < len(df)  # True if some lesions have several photos

# ---- the split ----
if grouped:
    # Cut into 20 equal-ish folds that respect groups (and classes if stratify),
    # then give 14 folds to train (70%), 3 to val (15%), 3 to test (15%).
    folds = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED) if stratify \
        else None
    df["fold"] = -1
    if folds:
        for k, (_, idx) in enumerate(folds.split(df, df["label"], df["group"])):
            df.loc[idx, "fold"] = k
    else:
        gss_groups = pd.Series(df["group"].unique()).sample(frac=1, random_state=SEED)
        fold_of = {g: i % 20 for i, g in enumerate(gss_groups)}
        df["fold"] = df["group"].map(fold_of)
    df["split"] = df["fold"].map(lambda k: "train" if k < 14 else ("val" if k < 17 else "test"))
    df = df.drop(columns="fold")
else:
    y = df["label"] if stratify else None
    train, rest = train_test_split(df, test_size=0.30, stratify=y, random_state=SEED)
    y_rest = rest["label"] if stratify else None
    val, test = train_test_split(rest, test_size=0.50, stratify=y_rest, random_state=SEED)
    df["split"] = ""
    df.loc[train.index, "split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.loc[test.index, "split"] = "test"

# ---- save and check ----
df[["image_path", "mask_path", "label", "group", "split"]].to_csv(OUTPUT, index=False)
print(f"\nSaved {OUTPUT}")
print("\nImages per split (target 70 / 15 / 15 %):")
counts = df["split"].value_counts().reindex(["train", "val", "test"])
for s, n in counts.items():
    print(f"  {s:5s}: {n:6d}  ({100 * n / len(df):.1f}%)")

# leakage check: no lesion/patient may appear in two splits
shared = df.groupby("group")["split"].nunique().gt(1).sum()
print("\nGroups found in more than one split (must be 0):", shared)

if stratify:
    print("\nClass proportions per split (%):")
    print((pd.crosstab(df["label"], df["split"], normalize="columns") * 100)
          .round(1)[["train", "val", "test"]])
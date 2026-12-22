"""
Retrain the SAME U-Net, with ONE change: COLOUR AUGMENTATION.

Why: the weakest classes (basal cell carcinoma, actinic keratosis) are often
pink / purple / pale, and the worst-15 images showed the model missing faint,
low-contrast borders. During training every image now gets a random:
  brightness  x0.8 - 1.2      (darker / lighter photo)
  contrast    x0.8 - 1.2      (flatter / punchier)
  saturation  x0.7 - 1.3      (greyer / more colourful)
  colour cast x0.9 - 1.1 per red/green/blue channel (different camera / light)
so the model must rely on shape and texture, not on one exact colour.
Everything else (split, seed, epochs, model, loss) is IDENTICAL to train_unet.py,
so any change in Dice comes from the colour augmentation alone.
Validation / test images are NOT changed.

Saves to NEW files, so your first model (unet_best.pt) is kept:
  unet_coloraug.pt, training_log_coloraug.csv, training_curve_coloraug.png
Run overnight:   caffeinate -i python train_unet_coloraug.py
Then compare:    python evaluate.py --model unet_coloraug.pt

----- original description of the training script -----
STEP 10 - Train a U-Net to segment skin lesions (deep learning).

What the model is:
  ENCODER = ResNet-18 (the same network family as in BIOM9027), already
            pre-trained on 1.2 million everyday photos (ImageNet). It turns the
            photo into feature maps: edges -> textures -> shapes, while the
            picture gets smaller (512 x 512 pixels -> 8 x 8).
  DECODER = goes back up to full size, step by step. At each step it joins
            ("skip connection") the encoder's feature map of the same size, so
            fine boundary detail is not lost. That U shape is the "U" in U-Net.
  OUTPUT  = one number per pixel: the probability that the pixel is lesion.

Training loop (the gradient descent from the deep learning slides):
  forward pass -> loss -> backpropagation -> update weights, repeated.
  Loss = binary cross-entropy (per pixel) + Dice loss (overlap of the shape).
  After every epoch (= one pass through all 7,014 training images) the model is
  scored on the 1,500 VALIDATION images; the best version is saved.

"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ================================ SETTINGS ================================
SIZE = 256          # images are resized to SIZE x SIZE pixels for training
EPOCHS = 25         # passes through the whole training set
BATCH = 16          # images per weight update
LR = 3e-4           # learning rate (step size of gradient descent)
SEED = 42
QUICK = "--quick" in sys.argv
if QUICK:
    EPOCHS = 1
# ===========================================================================

torch.manual_seed(SEED)
np.random.seed(SEED)
device = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
print("Training on:", device)

# ---------------------------------------------------------------- 1. data
def build_cache(split):
    """Resize every image + mask once and save them as two .npy files."""
    folder = Path(f"cache_{SIZE}")
    folder.mkdir(exist_ok=True)
    img_file, mask_file = folder / f"{split}_img.npy", folder / f"{split}_mask.npy"
    if img_file.exists():
        return np.load(img_file, mmap_mode="r"), np.load(mask_file, mmap_mode="r")
    df = pd.read_csv("split.csv")
    df = df[df["split"] == split].reset_index(drop=True)
    print(f"Making cache for {split} ({len(df)} images, only the first time) ...")
    imgs = np.zeros((len(df), SIZE, SIZE, 3), np.uint8)
    masks = np.zeros((len(df), SIZE, SIZE), np.uint8)
    for i, r in df.iterrows():
        imgs[i] = np.array(Image.open(r["image_path"]).convert("RGB")
                           .resize((SIZE, SIZE), Image.BILINEAR))
        m = Image.open(r["mask_path"]).convert("L").resize((SIZE, SIZE), Image.NEAREST)
        masks[i] = (np.array(m) > 127).astype(np.uint8)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1} / {len(df)}")
    np.save(img_file, imgs)
    np.save(mask_file, masks)
    return imgs, masks


train_x, train_y = build_cache("train")
val_x, val_y = build_cache("val")
if QUICK:
    train_x, train_y, val_x, val_y = train_x[:200], train_y[:200], val_x[:100], val_y[:100]
print(f"Train images: {len(train_x)}   Validation images: {len(val_x)}")

# ImageNet colour statistics (the pre-trained encoder expects this scaling)
MEAN = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)


def to_tensors(x, y, colour=False):
    """numpy uint8 batch -> normalised float tensors on the GPU.
    colour=True applies random colour augmentation (training only)."""
    x = torch.from_numpy(np.ascontiguousarray(x)).to(device).permute(0, 3, 1, 2).float() / 255
    y = torch.from_numpy(np.ascontiguousarray(y)).to(device).unsqueeze(1).float()
    if colour:
        x = colour_augment(x)
    return (x - MEAN) / STD, y


def colour_augment(x):
    """x: batch of photos, values 0-1, shape B x 3 x H x W. Each photo gets its own random values."""
    b = x.shape[0]
    def rand(lo, hi, shape=(b, 1, 1, 1)):
        return lo + (hi - lo) * torch.rand(shape, device=x.device)
    x = x * rand(0.8, 1.2)                                   # brightness
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * rand(0.8, 1.2) + m                         # contrast
    grey = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = grey + (x - grey) * rand(0.7, 1.3)                   # saturation
    x = x * rand(0.9, 1.1, (b, 3, 1, 1))                     # colour cast per channel
    return x.clamp(0, 1)


def augment(x, y):
    """Random flips and 90-degree rotations: a lesion is still a lesion
    upside down, so this gives the model 'new' training examples for free."""
    if torch.rand(1) < 0.5:
        x, y = x.flip(3), y.flip(3)
    if torch.rand(1) < 0.5:
        x, y = x.flip(2), y.flip(2)
    k = int(torch.randint(0, 4, (1,)))
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (2, 3))
    return x, y

# ---------------------------------------------------------------- 2. model
class Up(nn.Module):
    """Decoder step: double the size, join the skip connection, 2 convolutions."""
    def __init__(self, c_in, c_skip, c_out):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c_in + c_skip, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet18UNet(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            r = torchvision.models.resnet18(weights="IMAGENET1K_V1")  # pre-trained
            print("Loaded ImageNet pre-trained ResNet-18 encoder")
        except Exception as e:
            print("Could not download pre-trained weights, starting from random:", e)
            r = torchvision.models.resnet18(weights=None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)   # 1/2 size,  64 ch
        self.pool = r.maxpool                               # 1/4
        self.e1, self.e2, self.e3, self.e4 = r.layer1, r.layer2, r.layer3, r.layer4
        # sizes for a 256 input:  e1 64x64(64ch) e2 32x32(128) e3 16x16(256) e4 8x8(512)
        self.d4 = Up(512, 256, 256)
        self.d3 = Up(256, 128, 128)
        self.d2 = Up(128, 64, 64)
        self.d1 = Up(64, 64, 32)
        self.d0 = Up(32, 0, 16)
        self.out = nn.Conv2d(16, 1, 1)   # 1 output channel = lesion score

    def forward(self, x):
        s = self.stem(x)
        e1 = self.e1(self.pool(s))
        e2 = self.e2(e1)
        e3 = self.e3(e2)
        e4 = self.e4(e3)
        d = self.d4(e4, e3)
        d = self.d3(d, e2)
        d = self.d2(d, e1)
        d = self.d1(d, s)
        d = self.d0(d)
        return self.out(d)   # raw scores ("logits"); sigmoid gives probability


model = ResNet18UNet().to(device)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)  # LR slowly lowered
bce = nn.BCEWithLogitsLoss()


def dice_loss(logits, y):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return 1 - ((2 * inter + 1) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)).mean()


@torch.no_grad()
def validate():
    """Mean Dice on the validation set (threshold probability at 0.5)."""
    model.eval()
    scores = []
    for i in range(0, len(val_x), BATCH):
        x, y = to_tensors(val_x[i:i + BATCH], val_y[i:i + BATCH])
        pred = (torch.sigmoid(model(x)) > 0.5).float()
        inter = (pred * y).sum((1, 2, 3))
        total = pred.sum((1, 2, 3)) + y.sum((1, 2, 3))
        d = torch.where(total > 0, 2 * inter / total.clamp(min=1), torch.ones_like(total))
        scores.append(d.cpu())
    return torch.cat(scores).mean().item()

# ---------------------------------------------------------------- 3. train
log, best = [], -1
for epoch in range(1, EPOCHS + 1):
    model.train()
    t0, losses = time.time(), []
    order = np.random.permutation(len(train_x))
    for b in range(0, len(order), BATCH):
        idx = np.sort(order[b:b + BATCH])           # sorted = faster reading
        x, y = augment(*to_tensors(train_x[idx], train_y[idx], colour=True))
        logits = model(x)                           # forward pass
        loss = bce(logits, y) + dice_loss(logits, y)
        opt.zero_grad()
        loss.backward()                             # backpropagation
        opt.step()                                  # weight update
        losses.append(loss.item())
    sched.step()
    val_dice = validate()
    secs = time.time() - t0
    log.append({"epoch": epoch, "train_loss": np.mean(losses), "val_dice": val_dice, "seconds": secs})
    flag = ""
    if val_dice > best:
        best = val_dice
        torch.save(model.state_dict(), "unet_coloraug.pt")
        flag = "  <- best so far, saved"
    print(f"Epoch {epoch:2d}/{EPOCHS}  train loss {np.mean(losses):.3f}  "
          f"val Dice {val_dice:.3f}  ({secs / 60:.1f} min){flag}")

pd.DataFrame(log).to_csv("training_log_coloraug.csv", index=False)
h = pd.DataFrame(log)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(h["epoch"], h["train_loss"], "o-"); ax[0].set_title("Training loss (lower = better)")
ax[1].plot(h["epoch"], h["val_dice"], "o-", color="green"); ax[1].axhline(0.949, ls="--", color="grey")
ax[1].text(h["epoch"].iloc[0], 0.95, "first U-Net 0.949", fontsize=8)
ax[1].set_title("Validation Dice (higher = better)")
for a in ax:
    a.set_xlabel("epoch")
plt.tight_layout(); plt.savefig("training_curve_coloraug.png", dpi=90)
print(f"\nBest validation Dice: {best:.3f}  (first U-Net without colour augmentation: 0.949)")
print("Saved unet_coloraug.pt, training_log_coloraug.csv, training_curve_coloraug.png")

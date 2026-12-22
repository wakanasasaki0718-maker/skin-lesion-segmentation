"""The same U-Net as in train_unet.py, so other scripts can load unet_best.pt
without starting training. (Keep it identical to the model in train_unet.py.)"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

SIZE = 256
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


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
        # weights=None: the trained weights are loaded from unet_best.pt afterwards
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


def load_model(path="unet_best.pt"):
    device = ("mps" if torch.backends.mps.is_available()
              else "cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet18UNet()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval(), device

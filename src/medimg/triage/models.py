"""Two small networks chosen to run in a browser."""
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision.models as tv
from .common import CLASSES

class LesionNet(nn.Module):
    """ImageNet backbone, global average pooling, one linear layer.

    With this head the class activation map is exact, so the heatmap needs no gradients and can be exported."""
    def __init__(self, arch="efficientnet_b0", pretrained=True, drop=.4):
        super().__init__(); w = "DEFAULT" if pretrained else None
        if arch == "efficientnet_b0": self.features, dim = tv.efficientnet_b0(weights=w).features, 1280
        elif arch == "resnet18": self.features, dim = nn.Sequential(*list(tv.resnet18(weights=w).children())[:-2]), 512
        else: raise ValueError(f"unknown model {arch}")
        self.arch, self.drop, self.fc = arch, nn.Dropout(drop), nn.Linear(dim, len(CLASSES))
    def forward(self, x):
        return self.fc(self.drop(self.features(x).mean((2, 3))))
    def explain(self, x):
        """logits, unit-length embedding (for similar cases) and one activation map per class."""
        f = self.features(x); e = f.mean((2, 3))
        return self.fc(e), F.normalize(e, dim=1), F.conv2d(f, self.fc.weight[:, :, None, None])

class OutlineNet(nn.Module):
    """U-Net with a MobileNetV3 encoder: about 3.5M parameters."""
    TAPS = (1, 3, 6, 12, 15)                 # layers with strides 2, 4, 8, 16, 32
    def __init__(self, pretrained=True):
        super().__init__(); self.enc = tv.mobilenet_v3_large(weights="DEFAULT" if pretrained else None).features[:16]
        ch, wide = [16, 24, 40, 112, 160], [24, 32, 48, 96]
        block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))
        self.dec = nn.ModuleList(block((ch[4] if k == 3 else wide[k + 1]) + ch[k], wide[k]) for k in range(4))
        self.head = nn.Sequential(block(wide[0], 16), nn.Conv2d(16, 1, 1))
    def forward(self, x):
        skips, h = [], x
        for i, layer in enumerate(self.enc):
            h = layer(h)
            if i in self.TAPS: skips.append(h)
        h = skips[4]
        for k in (3, 2, 1, 0): h = self.dec[k](torch.cat([F.interpolate(h, scale_factor=2., mode="nearest"), skips[k]], 1))
        return self.head(F.interpolate(h, scale_factor=2., mode="nearest"))

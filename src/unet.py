"""U-Net with a torchvision ResNet-18 encoder: the main baseline model (D14, docs/MODEL.md).

Owner: Rith — card S1-02.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

ARCH = "unet_resnet18"
# The pretrained encoder expects RGB input normalised with the ImageNet statistics.
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def preprocess(img_bgr: np.ndarray) -> torch.Tensor:
    """OpenCV BGR uint8 HxWx3 -> normalised RGB float32 3xHxW."""
    rgb = torch.from_numpy(np.ascontiguousarray(img_bgr[..., ::-1])).permute(2, 0, 1).float().div_(255)
    return (rgb - MEAN) / STD


def _conv_block(cin: int, cout: int) -> nn.Sequential:
    """Two 3x3 convolutions, each followed by batch norm and ReLU."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNetResNet18(nn.Module):
    """Encoder: ResNet-18 stages at 1/2, 1/4, 1/8, 1/16, 1/32. Decoder: upsample, concatenate skip, conv block.

    Output: one lane logit per pixel at the input size (apply sigmoid for the probability).
    """

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)                      # 1/2,  64 ch
        self.encoder = nn.ModuleList([
            nn.Sequential(r.maxpool, r.layer1),                                 # 1/4,  64 ch
            r.layer2, r.layer3, r.layer4,                                       # 1/8 128, 1/16 256, 1/32 512
        ])
        self.decoder = nn.ModuleList([
            _conv_block(512 + 256, 256), _conv_block(256 + 128, 128),
            _conv_block(128 + 64, 64), _conv_block(64 + 64, 64),
        ])
        self.head = nn.Sequential(_conv_block(64, 32), nn.Conv2d(32, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        skips = [self.stem(x)]
        for stage in self.encoder:
            skips.append(stage(skips[-1]))
        y = skips.pop()
        for block, skip in zip(self.decoder, reversed(skips)):
            # Resize to the skip's exact size, not x2: 360 px does not halve evenly five times.
            y = F.interpolate(y, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            y = block(torch.cat([y, skip], dim=1))
        return self.head(F.interpolate(y, size=size, mode="bilinear", align_corners=False))

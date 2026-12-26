import math

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import ResNet34_Weights, resnet34

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
MIN_SCALE = 1e-3


def _block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


def scale(log_b):
    """Laplace scale from the network's log scale, held in [1e-3, 1]."""
    return log_b.clamp(math.log(MIN_SCALE), 0).exp()


class PoseNet(nn.Module):
    """ResNet-34 with a top-down head: mask, object coordinates and their scale for the requested object at stride 4."""

    def __init__(self, obj_ids, pretrained=True, width=128):
        super().__init__()
        self.obj_ids = [int(o) for o in obj_ids]
        n = len(self.obj_ids)
        body = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained is True else None)
        if pretrained and pretrained is not True:
            body.load_state_dict(torch.load(pretrained, map_location="cpu", weights_only=True))
        self.stem = nn.Sequential(body.conv1, body.bn1, body.relu, body.maxpool)
        self.layers = nn.ModuleList([body.layer1, body.layer2, body.layer3, body.layer4])
        self.lateral = nn.ModuleList([nn.Conv2d(c, width, 1) for c in (64, 128, 256, 512)])
        self.smooth = nn.ModuleList([_block(width, width) for _ in range(4)])
        self.out = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(width, n * 5, 1))
        with torch.no_grad():
            # above 0 the clamp in scale() has no gradient
            self.out[-1].bias.view(n, 5)[:, 4] = -1
        self.register_buffer("centers", torch.zeros(n, 3), persistent=False)
        self.register_buffer("extents", torch.full((n, 3), 2.0), persistent=False)

    def forward(self, x, idx):
        levels = []
        x = self.stem(x)
        for layer in self.layers:
            x = layer(x)
            levels.append(x)
        y = self.smooth[3](self.lateral[3](levels[3]))
        for i in (2, 1, 0):
            y = self.smooth[i](self.lateral[i](levels[i]) + F.interpolate(y, scale_factor=2, mode="nearest"))
        y = self.out(y)
        b, _, h, w = y.shape
        y = y.reshape(b, -1, 5, h, w)[torch.arange(b, device=y.device), idx]
        return y[:, :1], y[:, 1:4], y[:, 4:]

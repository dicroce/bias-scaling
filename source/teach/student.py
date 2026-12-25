from torch import nn
from .manifest import C


def student():
    layers = []
    prev = 3
    for width in C["channels"]:
        layers.extend([nn.Conv2d(prev, width, 3, padding=1), nn.GroupNorm(4, width),
                       nn.ReLU(), nn.MaxPool2d(2)])
        prev = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(prev, C.get("classes", 8)))


"""Vision-only driving network and its pixel preprocessing.

Shared verbatim by training and by the submitted agent, so both see the same views.
"""
from __future__ import annotations
import io
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
try:
    from PIL import Image
except ImportError:      # Only costs JPEG parity, never the race.
    Image = None

STACK = (0, 2, 4)        # Frames back, at 30 Hz, stacked into the wide view.
HISTORY = max(STACK) + 1
POWERUPS = 11


def halve(rgb):
    """640x360 uint8 RGB to 320x180 by a 2x2 box filter; the only stored or transferred form."""
    a = rgb.astype(np.uint16)
    return ((a[0::2, 0::2] + a[0::2, 1::2] + a[1::2, 0::2] + a[1::2, 1::2] + 2) >> 2).astype(np.uint8)


def stored(half, quality=85):
    """The JPEG round trip every training frame went through; raw frames shift steering by ~0.08."""
    if Image is None:
        return half
    buffer = io.BytesIO()
    Image.fromarray(half).save(buffer, "JPEG", quality=quality)
    return np.asarray(Image.open(buffer).convert("RGB"), np.uint8)


def block(c_in, c_out, stride=2):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.GroupNorm(8, c_out), nn.SiLU())


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.GroupNorm(8, c), nn.SiLU(),
                                  nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.GroupNorm(8, c))

    def forward(self, x):
        return F.silu(x + self.body(x))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.wide = nn.Sequential(block(3*len(STACK), 24), block(24, 48), Residual(48), block(48, 96), Residual(96),
                                  block(96, 128), Residual(128), nn.Flatten(), nn.Linear(128*6*10, 256), nn.SiLU())
        # Road ahead near the horizon, at twice the resolution of the wide view.
        self.far = nn.Sequential(block(3, 24), block(24, 48), block(48, 64), block(64, 64), nn.Flatten(),
                                 nn.Linear(64*3*10, 128), nn.SiLU())
        self.item = nn.Sequential(block(3, 16), block(16, 32), block(32, 48), nn.Flatten(),
                                  nn.Linear(48*4*4, 64), nn.SiLU())
        self.gauge = nn.Sequential(block(3, 16), block(16, 32), block(32, 48), nn.Flatten(),
                                   nn.Linear(48*7*8, 64), nn.SiLU())
        self.core = nn.Sequential(nn.Linear(256+128+64+64+1, 384), nn.SiLU(), nn.Linear(384, 256), nn.SiLU())
        self.steer = nn.Linear(256, 1)        # Curvature demand in [-2, 2]; agent.py turns it into steer.
        self.buttons = nn.Linear(256, 6)      # acceleration, brake, nitro, drift, fire, rescue.
        self.aux = nn.Linear(256, 4)          # speed, energy, position, on_road.
        self.status = nn.Linear(256, 2)       # Logits: on the road, stuck enough to need a rescue.
        self.powerup = nn.Linear(64, POWERUPS)

    def forward(self, frames, prev_drift):
        """frames: uint8 [B, len(STACK), 3, 180, 320], newest first. prev_drift: float [B]."""
        x = frames.float()/255.0 - 0.5
        newest = x[:, 0]
        wide = F.avg_pool2d(x.flatten(1, 2), 2)
        item_view = newest[..., 4:36, 145:177]
        item = self.item(item_view)
        z = torch.cat((self.wide(wide), self.far(newest[..., 50:95, 80:240]), item,
                       self.gauge(newest[..., 124:180, 256:320]), prev_drift[:, None]), 1)
        z = self.core(F.dropout(z, 0.1, self.training))
        return {"steer": 2*torch.tanh(self.steer(z)).squeeze(1), "buttons": self.buttons(z),
                "aux": self.aux(z), "status": self.status(z), "powerup": self.powerup(item)}

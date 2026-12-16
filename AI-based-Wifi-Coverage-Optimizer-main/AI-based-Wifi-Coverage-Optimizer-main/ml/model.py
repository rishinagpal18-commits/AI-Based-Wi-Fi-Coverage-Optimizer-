"""Compact PyTorch U-Net predicting excess path loss above free space.

The model accepts raw dataset feature channels in this fixed order:
wall-loss dB, router-position indicator, distance metres, band GHz,
TX power dBm, and cell size metres. Normalization is embedded in the model
so exported ONNX models accept the same raw inputs as the NumPy pipeline.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

INPUT_CHANNELS = 6
OUTPUT_CHANNELS = 1
DEFAULT_BASE_CHANNELS = 8
MODEL_VERSION = "wifi-twin-excess-loss-unet-v1"


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        groups = 4 if out_channels >= 4 and out_channels % 4 == 0 else 1
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ExcessLossUNet(nn.Module):
    """Small U-Net whose non-negative output is estimated excess path loss (dB)."""

    def __init__(self, in_channels: int = INPUT_CHANNELS,
                 base_channels: int = DEFAULT_BASE_CHANNELS) -> None:
        super().__init__()
        if in_channels != INPUT_CHANNELS:
            raise ValueError(f"Expected {INPUT_CHANNELS} input channels")
        if base_channels < 4 or base_channels % 4:
            raise ValueError("base_channels must be a positive multiple of 4 >= 4")
        b = int(base_channels)
        self.enc1 = ConvBlock(in_channels, b)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = ConvBlock(b, b * 2)
        self.pool2 = nn.MaxPool2d(2)
        self.bottleneck = ConvBlock(b * 2, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(b * 2, b)
        self.head = nn.Conv2d(b, OUTPUT_CHANNELS, kernel_size=1)
        self.base_channels = b

    @staticmethod
    def normalize_features(x: torch.Tensor) -> torch.Tensor:
        # Bounded engineering-scale normalizers. Raw X remains unchanged in NPZ/ONNX.
        wall_loss = torch.clamp(x[:, 0:1] / 60.0, min=0.0, max=2.0)
        router_position = x[:, 1:2]
        distance = torch.clamp(x[:, 2:3] / 30.0, min=0.0, max=2.0)
        band = (x[:, 3:4] - 2.4) / 2.6
        tx_power = x[:, 4:5] / 30.0
        cell_size = x[:, 5:6] / 0.5
        return torch.cat((wall_loss, router_position, distance, band, tx_power, cell_size), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != INPUT_CHANNELS:
            raise ValueError("Input must have shape [batch, 6, height, width]")
        # Two pooling operations require dimensions divisible by four.
        h, w = x.shape[-2:]
        pad_h = (-h) % 4
        pad_w = (-w) % 4
        x = self.normalize_features(x)
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d2 = self.dec2(torch.cat((self.up2(b), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        # Excess loss is constrained to be nonnegative by construction.
        result = F.softplus(self.head(d1))
        return result[..., :h, :w]

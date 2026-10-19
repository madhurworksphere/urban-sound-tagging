"""Common wrapper: every model owns its own front-end.

Keeping the log-mel transform inside the module means (a) a checkpoint is
self-contained, and (b) the latency figures we report are end-to-end from PCM,
which is what a sensor node actually pays.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..features import FeatureConfig, LogMelFrontEnd, SpecAugment


class AudioClassifier(nn.Module):
    def __init__(self, feat: FeatureConfig, n_classes: int, spec_augment: bool = True):
        super().__init__()
        self.feat = feat
        self.n_classes = n_classes
        self.frontend = LogMelFrontEnd(feat)
        self.spec_augment = SpecAugment() if spec_augment else nn.Identity()

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def head(self, emb: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, waveform: torch.Tensor, return_embedding: bool = False):
        spec = self.frontend(waveform)
        spec = self.spec_augment(spec)
        emb = self.encode(spec)
        logits = self.head(emb)
        if return_embedding:
            return logits, emb
        return logits

    def forward_spec(self, spec: torch.Tensor) -> torch.Tensor:
        """Entry point for mixup, which mixes in the spectrogram domain."""
        spec = self.spec_augment(spec)
        return self.head(self.encode(spec))


class ConvBlock(nn.Module):
    """Two 3x3 convs + BN + ReLU, then average pooling (PANNs-style block)."""

    def __init__(self, in_ch: int, out_ch: int, pool: tuple[int, int] = (2, 2), dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.pool = nn.AvgPool2d(pool) if pool else nn.Identity()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        return self.drop(self.pool(x))

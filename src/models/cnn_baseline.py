"""VGG-style CNN baseline -- the reference the hybrid must beat.

Four conv blocks with 2x2 average pooling, then global pooling over both axes.
This is the standard urban-sound CNN: strong local spectro-temporal modelling,
but its receptive field is bounded, so evidence spread over seconds (a siren
sweep, an idling engine) is only captured by the final global average.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..features import FeatureConfig
from .base import AudioClassifier, ConvBlock


class CNNBaseline(AudioClassifier):
    def __init__(
        self,
        feat: FeatureConfig,
        n_classes: int,
        channels: tuple[int, ...] = (64, 128, 256, 512),
        dropout: float = 0.2,
        spec_augment: bool = True,
    ):
        super().__init__(feat, n_classes, spec_augment)
        blocks, in_ch = [], 1
        for ch in channels:
            blocks.append(ConvBlock(in_ch, ch, pool=(2, 2), dropout=dropout))
            in_ch = ch
        self.blocks = nn.Sequential(*blocks)
        self.embed_dim = in_ch
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_ch, n_classes)

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        x = self.blocks(spec)                       # (B, C, F', T')
        x = x.mean(dim=2)                           # collapse frequency -> (B, C, T')
        x = x.mean(dim=2) + x.amax(dim=2)           # mean+max over time
        return x

    def head(self, emb: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(emb))

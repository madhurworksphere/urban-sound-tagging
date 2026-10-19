"""A tiny synthetic audio dataset used by `scripts/smoke_test.py`.

It exists so the whole pipeline -- front-end, models, losses, metrics, latency
profiler -- can be exercised end to end on a laptop with no downloads, before
any GPU time is spent. It is NOT used for any reported result.
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticAudio(Dataset):
    def __init__(
        self,
        n_items: int = 64,
        n_classes: int = 8,
        sample_rate: int = 22050,
        clip_seconds: float = 4.0,
        multi_label: bool = False,
        seed: int = 0,
    ):
        self.n_items = n_items
        self.n_classes = n_classes
        self.sample_rate = sample_rate
        self.length = int(sample_rate * clip_seconds)
        self.multi_label = multi_label
        self.classes: List[str] = [f"class_{i}" for i in range(n_classes)]
        self.rng = np.random.default_rng(seed)
        self._labels = [self._make_label(i) for i in range(n_items)]

    def _make_label(self, i: int):
        if not self.multi_label:
            return i % self.n_classes
        vec = np.zeros(self.n_classes, dtype=np.float32)
        k = 1 + (i % 3)
        vec[self.rng.choice(self.n_classes, size=k, replace=False)] = 1.0
        return vec

    def __len__(self) -> int:
        return self.n_items

    def __getitem__(self, idx: int):
        label = self._labels[idx]
        t = torch.arange(self.length, dtype=torch.float32) / self.sample_rate
        wav = torch.zeros(self.length)
        active = [label] if not self.multi_label else np.flatnonzero(label).tolist()
        for c in active:
            f0 = 200.0 * (c + 1)
            wav += torch.sin(2 * math.pi * f0 * t) / max(len(active), 1)
        wav += 0.05 * torch.randn(self.length)
        wav = wav.unsqueeze(0)
        if self.multi_label:
            return wav, torch.from_numpy(np.asarray(label, dtype=np.float32))
        return wav, torch.tensor(int(label), dtype=torch.long)

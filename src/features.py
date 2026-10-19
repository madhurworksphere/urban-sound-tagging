"""Log-mel spectrogram front-end and spectrogram-domain augmentation.

The front-end is a `nn.Module` so it lives on the same device as the model and is
counted once in the latency budget: everything the deployed edge node would have
to compute is inside the timed region.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torchaudio


@dataclass
class FeatureConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 128
    f_min: float = 20.0
    f_max: float | None = None      # defaults to sample_rate / 2
    clip_seconds: float = 4.0
    top_db: float = 80.0

    @property
    def n_frames(self) -> int:
        """Frames produced for a clip of `clip_seconds` (centre-padded STFT)."""
        return int(self.clip_seconds * self.sample_rate) // self.hop_length + 1


class LogMelFrontEnd(nn.Module):
    """Waveform (B, T) -> log-mel (B, 1, n_mels, n_frames), per-clip normalised."""

    def __init__(self, cfg: FeatureConfig):
        super().__init__()
        self.cfg = cfg
        self.melspec = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
            f_min=cfg.f_min,
            f_max=cfg.f_max or cfg.sample_rate / 2,
            n_mels=cfg.n_mels,
            power=2.0,
        )
        self.to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=cfg.top_db)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 3:            # (B, 1, T) -> (B, T)
            waveform = waveform.squeeze(1)
        # The front-end is always computed in fp32, even inside an autocast
        # region. Under fp16 the mel filterbank matmul overflows: MelSpectrogram
        # uses power=2.0, and squared STFT magnitudes routinely exceed the fp16
        # maximum of 65504, giving inf -> AmplitudeToDB -> NaN, which then
        # propagates silently through the whole network. Only the front-end is
        # forced; the model itself still benefits from mixed precision.
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            waveform = waveform.float()
            mel = self.melspec(waveform)   # (B, n_mels, n_frames)
            logmel = self.to_db(mel)
        # Per-clip standardisation: removes recording-gain differences between the
        # heterogeneous sensors in a city-scale deployment.
        mean = logmel.mean(dim=(1, 2), keepdim=True)
        std = logmel.std(dim=(1, 2), keepdim=True).clamp_min(1e-5)
        logmel = (logmel - mean) / std
        return logmel.unsqueeze(1)         # (B, 1, n_mels, n_frames)


class SpecAugment(nn.Module):
    """Frequency and time masking (Park et al., 2019). Training only."""

    def __init__(self, freq_mask: int = 24, time_mask: int = 48, n_freq: int = 2, n_time: int = 2):
        super().__init__()
        self.freq_masks = nn.ModuleList(
            [torchaudio.transforms.FrequencyMasking(freq_mask) for _ in range(n_freq)]
        )
        self.time_masks = nn.ModuleList(
            [torchaudio.transforms.TimeMasking(time_mask) for _ in range(n_time)]
        )

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return spec
        for m in self.freq_masks:
            spec = m(spec)
        for m in self.time_masks:
            spec = m(spec)
        return spec


def mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.3) -> Tuple[torch.Tensor, torch.Tensor]:
    """Batch mixup on spectrograms and (soft or multi-hot) targets.

    For the multi-label SONYC task the mixed target is the convex combination of
    the two multi-hot vectors, which keeps the co-occurrence statistics that a
    hard union would destroy.
    """
    if alpha <= 0:
        return x, y
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    lam = max(lam, 1.0 - lam)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[idx], lam * y + (1.0 - lam) * y[idx]


def fix_length(waveform: torch.Tensor, target_len: int, random_crop: bool = False) -> torch.Tensor:
    """Pad (zero) or crop a 1-D waveform to exactly `target_len` samples."""
    n = waveform.shape[-1]
    if n == target_len:
        return waveform
    if n > target_len:
        start = int(torch.randint(0, n - target_len + 1, (1,))) if random_crop else (n - target_len) // 2
        return waveform[..., start:start + target_len]
    pad = target_len - n
    left = int(torch.randint(0, pad + 1, (1,))) if random_crop else 0
    return torch.nn.functional.pad(waveform, (left, pad - left))

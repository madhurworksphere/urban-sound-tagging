"""Audio file loading.

torchaudio 2.9+ removed its built-in decoding backends and delegates
`torchaudio.load` to TorchCodec, which needs a matching FFmpeg install. Rather
than add that dependency, we decode with libsndfile via `soundfile`, which
handles every format in UrbanSound8K and SONYC-UST (WAV/FLAC, 8/16/24/32-bit,
mono and stereo) and is already a requirement.

`torchaudio` is kept as a fallback so the code still works in environments where
TorchCodec is installed and soundfile is not.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch

try:
    import soundfile as sf
    _HAVE_SOUNDFILE = True
except ImportError:                                  # pragma: no cover
    _HAVE_SOUNDFILE = False


def load_audio(path: str | Path, mono: bool = True) -> Tuple[torch.Tensor, int]:
    """Return (waveform[C, T] float32 in [-1, 1], sample_rate).

    UrbanSound8K contains a handful of clips that are shorter than their
    metadata claims, and a few with zero frames; those come back as an empty
    tensor rather than raising, and `fix_length` pads them. A silent clip is a
    real (if degenerate) training example, not a crash.
    """
    path = str(path)
    if _HAVE_SOUNDFILE:
        # always_2d gives (frames, channels) even for mono, so the transpose
        # below is uniform.
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(data).transpose(0, 1).contiguous()   # (C, T)
    else:                                            # pragma: no cover
        import torchaudio
        wav, sr = torchaudio.load(path)
        wav = wav.float()

    if mono and wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    elif mono and wav.shape[0] == 0:
        wav = torch.zeros(1, 0)
    return wav, int(sr)

"""Frozen PANNs CNN14 linear probe: the pretrained-CNN counterpart to the frozen
AST probe.

The AST probe shows what a pretrained *transformer* buys over from-scratch
models, but on its own it cannot say whether the gain comes from pretraining or
from the transformer architecture. CNN14 (Kong et al., 2020) is a convolutional
network pretrained on the same AudioSet corpus, so probing both under one
protocol separates the two.

The 16 kHz CNN14 checkpoint is used so that both pretrained probes see audio at
the same sample rate. Each backbone is fed the input it was pretrained on: here
the PANNs log-mel front-end (512-point STFT, 160-sample hop, 64 mel bands,
50 Hz - 8 kHz), with the mel filterbank read from the checkpoint itself.

Weights: Cnn14_16k_mAP=0.438.pth from Zenodo record 3987831 (CC BY 4.0),
md5 362fc5ff18f1d6ad2f6d464b45893f2c. Loaded with the restricted unpickler
(weights_only=True), so no pickled code is executed.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features import FeatureConfig
from .base import AudioClassifier

CNN14_SR = 16000


class PannsLogMel(nn.Module):
    """Waveform (B, T) -> PANNs log-mel (B, 1, frames, 64), as in torchlibrosa."""

    def __init__(self, n_fft: int = 512, hop: int = 160, n_mels: int = 64):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.register_buffer("melW", torch.zeros(n_fft // 2 + 1, n_mels))

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 3:
            waveform = waveform.squeeze(1)
        with torch.autocast(device_type=waveform.device.type, enabled=False):
            stft = torch.stft(waveform.float(), self.n_fft, hop_length=self.hop,
                              win_length=self.n_fft, window=self.window, center=True,
                              pad_mode="reflect", return_complex=True)
            power = stft.real ** 2 + stft.imag ** 2                 # (B, F, T)
            mel = torch.matmul(power.transpose(1, 2), self.melW)    # (B, T, M)
            logmel = 10.0 * torch.log10(mel.clamp_min(1e-10))
        return logmel.unsqueeze(1)


class _ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x: torch.Tensor, pool) -> torch.Tensor:
        x = F.relu_(self.bn1(self.conv1(x)))
        x = F.relu_(self.bn2(self.conv2(x)))
        return F.avg_pool2d(x, kernel_size=pool)


class Cnn14Body(nn.Module):
    """CNN14 from the log-mel input onwards; parameter names match the checkpoint."""

    def __init__(self, n_mels: int = 64, n_audioset: int = 527):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(n_mels)
        chans = [1, 64, 128, 256, 512, 1024, 2048]
        for i in range(6):
            setattr(self, "conv_block%d" % (i + 1), _ConvBlock(chans[i], chans[i + 1]))
        self.fc1 = nn.Linear(2048, 2048)
        self.fc_audioset = nn.Linear(2048, n_audioset)

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn0(x.transpose(1, 3)).transpose(1, 3)
        for i in range(6):
            x = getattr(self, "conv_block%d" % (i + 1))(x, (2, 2) if i < 5 else (1, 1))
            x = F.dropout(x, p=0.2, training=self.training)
        x = x.mean(dim=3)
        x = x.max(dim=2).values + x.mean(dim=2)
        x = F.dropout(x, p=0.5, training=self.training)
        return F.relu_(self.fc1(x))

    def audioset(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc_audioset(self.embed(x)))


def _load_checkpoint(path: str) -> dict:
    """Load the PANNs state dict with the restricted (weights_only) unpickler.

    The checkpoint is in PyTorch's legacy format and stores one NumPy array
    besides its tensors. Its pickle references only tensor storages,
    OrderedDict, codecs.encode and NumPy's array/dtype rebuild functions, so
    exactly those NumPy names are allowlisted; anything else still fails.
    """
    import numpy as np
    allowed = [(np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
               (np.ndarray, "numpy.ndarray"), (np.dtype, "numpy.dtype"),
               type(np.dtype(np.float64)), type(np.dtype(np.int64))]
    with torch.serialization.safe_globals(allowed):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
    return ckpt.get("model", ckpt)


class CNN14Probe(AudioClassifier):
    def __init__(self, feat: FeatureConfig, n_classes: int, checkpoint: str,
                 freeze_backbone: bool = True, spec_augment: bool = False):
        super().__init__(feat, n_classes, spec_augment)
        if feat.sample_rate != CNN14_SR:
            raise ValueError("the 16 kHz CNN14 needs features.sample_rate: 16000")
        self.frontend = PannsLogMel()
        self.backbone = Cnn14Body()
        state = _load_checkpoint(checkpoint)
        with torch.no_grad():
            self.frontend.melW.copy_(state["logmel_extractor.melW"])
        body = {k: v for k, v in state.items()
                if not k.startswith(("spectrogram_extractor.", "logmel_extractor."))}
        self.backbone.load_state_dict(body, strict=True)
        self.frozen = freeze_backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.fc = nn.Linear(2048, n_classes)

    def train(self, mode: bool = True):
        # A frozen backbone stays in eval mode: its BatchNorm statistics are part
        # of the pretrained representation and must not drift to the new data.
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        return self.backbone.embed(spec)

    def head(self, emb: torch.Tensor) -> torch.Tensor:
        return self.fc(emb)

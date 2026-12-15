"""Third arm: transfer learning from a pretrained Audio Spectrogram Transformer.

This is the accuracy ceiling of the comparison and, deliberately, the worst point
on the efficiency axis (~87 M parameters). It requires `transformers` and a
network download; if either is missing the model raises a clear error rather than
silently substituting something else, so a reported AST number is always a real
AST number.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..features import FeatureConfig
from .base import AudioClassifier

_DEFAULT_CKPT = "MIT/ast-finetuned-audioset-10-10-0.4593"


class ASTTransfer(AudioClassifier):
    def __init__(
        self,
        feat: FeatureConfig,
        n_classes: int,
        checkpoint: str = _DEFAULT_CKPT,
        freeze_backbone: bool = False,
        spec_augment: bool = False,
        native_frontend: bool = False,
    ):
        super().__init__(feat, n_classes, spec_augment)
        try:
            from transformers import ASTConfig, ASTModel
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "The AST arm needs `pip install transformers`. "
                "Run the CNN and hybrid arms without it, or install it to enable this arm."
            ) from exc

        self.backbone = ASTModel.from_pretrained(checkpoint)
        cfg: "ASTConfig" = self.backbone.config
        # AST expects Kaldi fbank features: (B, n_frames, 128) normalised to
        # mean 0 / std 0.5, so we adapt our own front-end output rather than
        # maintaining a second feature pipeline.
        self.max_length = cfg.max_length
        self.embed_dim = cfg.hidden_size
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
        self.fc = nn.Linear(cfg.hidden_size, n_classes)
        # native_frontend feeds the backbone the input it was pretrained on:
        # 16 kHz Kaldi fbank, 128 bins, normalised with the AudioSet statistics,
        # computed by the checkpoint's own feature extractor. Without it the
        # backbone receives the shared 22.05 kHz log-mel front-end, rescaled.
        self.native = native_frontend
        if native_frontend:
            if feat.sample_rate != 16000:
                raise ValueError("the native AST front-end needs features.sample_rate: 16000")
            self.frontend = ASTNativeFrontEnd(checkpoint)

    def _adapt(self, spec: torch.Tensor) -> torch.Tensor:
        x = spec.squeeze(1).transpose(1, 2)              # (B, T, n_mels)
        x = x * 0.5                                      # our front-end is unit-variance
        t = x.size(1)
        if t < self.max_length:
            x = nn.functional.pad(x, (0, 0, 0, self.max_length - t))
        elif t > self.max_length:
            x = x[:, : self.max_length]
        return x

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_values=spec if self.native else self._adapt(spec))
        return out.pooler_output

    def head(self, emb: torch.Tensor) -> torch.Tensor:
        return self.fc(emb)


class ASTNativeFrontEnd(nn.Module):
    """Waveform (B, T) at 16 kHz -> AST input (B, 1024, 128), via the
    checkpoint's own feature extractor (the reference implementation)."""

    def __init__(self, checkpoint: str = _DEFAULT_CKPT):
        super().__init__()
        from transformers import ASTFeatureExtractor
        # The AudioSet checkpoint's published preprocessing, stated explicitly
        # so nothing is fetched from the Hub: 16 kHz, 128-bin Kaldi fbank,
        # 1024 frames, normalised by the AudioSet mean and standard deviation.
        self.extractor = ASTFeatureExtractor(
            feature_size=1, sampling_rate=16000, num_mel_bins=128, max_length=1024,
            padding_value=0.0, do_normalize=True, mean=-4.2677393, std=4.5689974)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.dim() == 3:
            waveform = waveform.squeeze(1)
        clips = [w for w in waveform.detach().float().cpu().numpy()]
        feats = self.extractor(clips, sampling_rate=16000, return_tensors="pt")
        return feats["input_values"].to(waveform.device)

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
        out = self.backbone(input_values=self._adapt(spec))
        return out.pooler_output

    def head(self, emb: torch.Tensor) -> torch.Tensor:
        return self.fc(emb)

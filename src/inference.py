"""Single-clip inference: the shared core behind the CLI and the demo server.

Loads a checkpoint, runs one audio file through the exact deployed path (raw PCM
-> log-mel -> model), and returns the class scores together with the two things
that make the decision inspectable: the spectrogram the model actually saw, and
the attention-pooling weights over time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from .datasets.audio_io import load_audio
from .features import FeatureConfig, fix_length
from .models import build_model
from .utils import get_device, load_checkpoint


@dataclass
class Prediction:
    classes: List[str]
    scores: np.ndarray                 # probabilities, one per class
    multi_label: bool
    spectrogram: np.ndarray            # (n_mels, n_frames), as fed to the model
    attention: np.ndarray | None       # (n_tokens,) pooling weights, hybrid only
    clip_seconds: float
    sample_rate: int
    thresholds: np.ndarray | None = None
    meta: Dict = field(default_factory=dict)

    def ranked(self) -> List[tuple]:
        order = np.argsort(-self.scores)
        return [(self.classes[i], float(self.scores[i]), self._fires(i)) for i in order]

    def _fires(self, i: int) -> bool:
        if not self.multi_label:
            return i == int(self.scores.argmax())
        t = 0.5 if self.thresholds is None else float(self.thresholds[i])
        return bool(self.scores[i] >= t)

    def summary(self) -> str:
        if self.multi_label:
            active = [c for c, s, f in self.ranked() if f]
            return ", ".join(active) if active else "no source above threshold"
        top, score, _ = self.ranked()[0]
        return "%s (%.1f%%)" % (top, 100 * score)


class Classifier:
    """A loaded checkpoint, ready to score audio files."""

    def __init__(self, checkpoint: str | Path, device: str = "cpu"):
        ckpt = load_checkpoint(checkpoint)
        self.cfg = ckpt["config"]
        self.classes: List[str] = ckpt["classes"]
        self.device = get_device(device)
        self.feat = FeatureConfig(**self.cfg.get("features", {}))
        # Must list every multi-label dataset. Omitting one makes the demo score
        # a multi-label model with softmax, which silently turns independent
        # per-class probabilities into a forced single-winner choice.
        self.multi_label = self.cfg["data"]["name"].lower() in {
            "sonyc", "sonyc-ust", "poly", "us8k-poly", "polyphonic",
        }

        self.model = build_model(self.cfg["model"], feat=self.feat,
                                 n_classes=len(self.classes)).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()

        # Per-class thresholds fitted on validation, if the run recorded them.
        self.thresholds = None
        metrics = Path(checkpoint).parent / "metrics.json"
        if metrics.exists():
            import json
            with open(metrics, "r", encoding="utf-8") as fh:
                m = json.load(fh)
            tuned = m.get("val", {}).get("tuned_thresholds")
            if tuned:
                self.thresholds = np.array([tuned.get(c, 0.5) for c in self.classes])

        self.model_name = (self.cfg["model"] if isinstance(self.cfg["model"], str)
                           else self.cfg["model"].get("name", "model"))

    @torch.no_grad()
    def predict_waveform(self, wav: torch.Tensor, sr: int) -> Prediction:
        if sr != self.feat.sample_rate:
            import torchaudio
            wav = torchaudio.functional.resample(wav, sr, self.feat.sample_rate)
        target = int(self.feat.clip_seconds * self.feat.sample_rate)
        wav = fix_length(wav, target, random_crop=False).to(self.device)
        if wav.dim() == 2:
            wav = wav.unsqueeze(0)                     # (1, 1, T)

        spec = self.model.frontend(wav)
        logits = self.model.head(self.model.encode(spec))

        scores = (torch.sigmoid(logits) if self.multi_label
                  else torch.softmax(logits, dim=-1))[0].cpu().numpy()
        attn = getattr(self.model, "last_attention", None)
        attn = attn[0].cpu().numpy() if attn is not None else None

        return Prediction(
            classes=self.classes, scores=scores, multi_label=self.multi_label,
            spectrogram=spec[0, 0].cpu().numpy(), attention=attn,
            clip_seconds=self.feat.clip_seconds, sample_rate=self.feat.sample_rate,
            thresholds=self.thresholds,
            meta={"model": self.model_name, "device": str(self.device)},
        )

    def predict_file(self, path: str | Path) -> Prediction:
        wav, sr = load_audio(path, mono=True)
        if wav.shape[-1] == 0:
            raise ValueError("%s contains no audio frames" % path)
        pred = self.predict_waveform(wav, sr)
        pred.meta["file"] = Path(path).name
        return pred


def find_checkpoint(results_dir: str | Path = "results_5fold",
                    prefer: str = "hybrid") -> Path | None:
    """Best available checkpoint: prefer `prefer`, else any completed run."""
    root = Path(results_dir)
    candidates = sorted(root.glob("*/best.pt")) if root.exists() else []
    if not candidates:
        for alt in (Path("results"), Path("results_5fold")):
            if alt.exists():
                candidates += sorted(alt.glob("*/best.pt"))
    if not candidates:
        return None
    preferred = [c for c in candidates if prefer in c.parent.name]
    return (preferred or candidates)[0]

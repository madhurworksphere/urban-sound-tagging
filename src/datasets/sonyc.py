"""SONYC Urban Sound Tagging (SONYC-UST v2.3): 10 s clips from the SONYC acoustic
sensor network in New York City, annotated with 8 coarse / 23 fine tags.

This is a *multi-label* problem with heavy co-occurrence and heavy class
imbalance -- the setting that actually reflects a deployed noise monitor, and the
one on which a CNN-Transformer has something to prove.

Label handling follows the DCASE 2020 Task 5 protocol:
  * the training split carries several crowdsourced annotators per clip, which we
    reduce to a soft target (the fraction of annotators who marked the tag);
  * the validate/test splits carry a verified ground truth (`annotator_id <= 0`),
    which we use as a hard multi-hot target.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

from ..features import FeatureConfig, fix_length
from .audio_io import load_audio

SONYC_COARSE_CLASSES: List[str] = [
    "engine", "machinery-impact", "non-machinery-impact", "powered-saw",
    "alert-signal", "music", "human-voice", "dog",
]

_COARSE_RE = re.compile(r"^(\d+)_([a-z\-]+)_presence$")
_FINE_RE = re.compile(r"^(\d+)-(\d+|X)_([a-z\-]+)_presence$")


class SonycUST(Dataset):
    """Returns (waveform[1, T], target[float32, n_classes])."""

    multi_label = True

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        taxonomy: str = "coarse",
        feat: FeatureConfig | None = None,
        train: bool | None = None,
        annotations: str | Path | None = None,
        soft_targets: bool = True,
        audio_subdir: str | None = None,
    ):
        self.root = Path(root)
        self.split = split
        self.taxonomy = taxonomy
        self.feat = feat or FeatureConfig()
        self.train = (split == "train") if train is None else train
        self.soft_targets = soft_targets and self.train
        self.target_len = int(self.feat.clip_seconds * self.feat.sample_rate)
        self.audio_subdir = audio_subdir

        ann_path = Path(annotations) if annotations else self.root / "annotations.csv"
        if not ann_path.exists():
            raise FileNotFoundError(
                f"SONYC-UST annotations not found at {ann_path}. "
                "Download SONYC-UST v2.3 from https://zenodo.org/record/3966543 "
                "and point --data-root at the extracted folder."
            )
        ann = pd.read_csv(ann_path, low_memory=False)
        ann = ann[ann["split"] == split]
        if ann.empty:
            raise ValueError(f"no rows for split='{split}' in {ann_path}")

        self.label_cols, self.classes = self._select_label_columns(ann.columns)
        self.df = self._aggregate(ann)

    # ---------------------------------------------------------------- labels
    def _select_label_columns(self, columns: Sequence[str]):
        cols, names = [], []
        for col in columns:
            if self.taxonomy == "coarse":
                m = _COARSE_RE.match(col)
                if m:
                    cols.append(col)
                    names.append(m.group(2))
            else:
                m = _FINE_RE.match(col)
                if m:
                    cols.append(col)
                    names.append(f"{m.group(1)}-{m.group(2)}_{m.group(3)}")
        if not cols:
            raise ValueError(f"no {self.taxonomy} '*_presence' columns found in annotations.csv")
        # Sort by the taxonomy index encoded in the column name ("3-2_..." ->
        # (3, 2)) so the class order is the dataset's own, not alphabetical.
        # `sorted` on tuple keys, not np.argsort, which cannot rank tuples.
        order = sorted(range(len(cols)), key=lambda i: _sort_key(cols[i]))
        return [cols[i] for i in order], [names[i] for i in order]

    def _aggregate(self, ann: pd.DataFrame) -> pd.DataFrame:
        """One row per audio file, with an n_classes-vector target."""
        verified = ann[ann["annotator_id"] <= 0] if "annotator_id" in ann.columns else ann.iloc[0:0]
        if not self.train and not verified.empty:
            src, agg = verified, "max"
        else:
            src, agg = ann[ann.get("annotator_id", 1) > 0] if "annotator_id" in ann.columns else ann, (
                "mean" if self.soft_targets else "max"
            )
            if src.empty:
                src = ann
        grouped = src.groupby("audio_filename")[self.label_cols].agg(agg)
        # '-1' encodes "annotator unsure"; treat it as absent.
        grouped = grouped.clip(lower=0.0)
        out = grouped.reset_index()
        out["target"] = list(grouped.to_numpy(dtype=np.float32))
        return out[["audio_filename", "target"]].reset_index(drop=True)

    # ---------------------------------------------------------------- access
    def __len__(self) -> int:
        return len(self.df)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def positives_per_class(self, threshold: float = 0.5) -> np.ndarray:
        stack = np.stack(self.df["target"].to_numpy())
        return (stack >= threshold).sum(axis=0)

    def pos_weight(self, threshold: float = 0.5, cap: float = 20.0) -> torch.Tensor:
        """Per-class BCE positive weight = N_neg / N_pos, capped to stay stable."""
        pos = self.positives_per_class(threshold).astype(np.float64)
        neg = len(self.df) - pos
        w = np.divide(neg, np.maximum(pos, 1.0))
        return torch.tensor(np.clip(w, 1.0, cap), dtype=torch.float32)

    def _audio_path(self, filename: str) -> Path:
        if self.audio_subdir:
            return self.root / self.audio_subdir / filename
        for candidate in (self.root / "audio" / self.split / filename,
                          self.root / "audio" / filename,
                          self.root / filename):
            if candidate.exists():
                return candidate
        return self.root / "audio" / filename

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wav, sr = load_audio(self._audio_path(str(row["audio_filename"])), mono=True)
        if sr != self.feat.sample_rate:
            wav = torchaudio.functional.resample(wav, sr, self.feat.sample_rate)
        wav = fix_length(wav, self.target_len, random_crop=self.train)
        return wav, torch.from_numpy(np.asarray(row["target"], dtype=np.float32))


def _sort_key(col: str):
    head = col.split("_")[0]
    parts = re.split(r"[-]", head)
    return tuple(int(p) if p.isdigit() else 99 for p in parts)

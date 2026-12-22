"""US8K-Poly: synthetic polyphonic urban soundscapes built from UrbanSound8K.

Multi-label, 10 classes, 10-second clips, with exact ground truth: the class,
onset and duration of every event. "Polyphony" in this module (the
min_/max_polyphony filters and polyphony()) is the number of events in a clip,
not the overlap: onsets are random, so events need not overlap. Built by
scripts/make_polyphonic.py; see that file for the construction and the fold
partition.

This is the dataset on which gap G3 -- does self-attention help when sources
overlap? -- is actually testable, because the annotated timing gives the exact
overlap in every clip (scripts/poly_overlap_budget.py --by peak) instead of
leaving it an unknown property of the recording site.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ..features import FeatureConfig, fix_length
from .audio_io import load_audio
from .urbansound8k import US8K_CLASSES


class PolyphonicUrban(Dataset):
    """Returns (waveform[1, T], target[float32, 10])."""

    multi_label = True
    classes: List[str] = US8K_CLASSES

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        feat: FeatureConfig | None = None,
        train: bool | None = None,
        max_polyphony: int | None = None,
        min_polyphony: int | None = None,
    ):
        self.root = Path(root)
        self.split = split
        self.feat = feat or FeatureConfig(clip_seconds=10.0)
        self.train = (split == "train") if train is None else train
        self.target_len = int(self.feat.clip_seconds * self.feat.sample_rate)

        ann = self.root / "annotations.csv"
        if not ann.exists():
            raise FileNotFoundError(
                "US8K-Poly not found at %s. Build it with "
                "`python scripts/make_polyphonic.py`." % ann
            )
        df = pd.read_csv(ann)
        df = df[df["split"] == split]
        # Polyphony filters let the evaluation set be sliced by overlap without
        # regenerating audio -- this is how the G3 question gets answered.
        if min_polyphony is not None:
            df = df[df["n_events"] >= min_polyphony]
        if max_polyphony is not None:
            df = df[df["n_events"] <= max_polyphony]
        if df.empty:
            raise ValueError("no clips for split='%s' with the given polyphony filter" % split)
        self.df = df.reset_index(drop=True)
        self.label_cols = ["%s_presence" % c for c in self.classes]

    def __len__(self) -> int:
        return len(self.df)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def positives_per_class(self, threshold: float = 0.5) -> np.ndarray:
        return (self.df[self.label_cols].to_numpy() >= threshold).sum(axis=0)

    def pos_weight(self, threshold: float = 0.5, cap: float = 20.0) -> torch.Tensor:
        pos = self.positives_per_class(threshold).astype(np.float64)
        neg = len(self.df) - pos
        w = np.divide(neg, np.maximum(pos, 1.0))
        return torch.tensor(np.clip(w, 1.0, cap), dtype=torch.float32)

    def polyphony(self) -> np.ndarray:
        return self.df["n_events"].to_numpy()

    def events(self, idx: int) -> list:
        """Ground-truth event list (class, onset, duration, SNR) for one clip."""
        raw = self.df.iloc[idx].get("events")
        try:
            return ast.literal_eval(raw) if isinstance(raw, str) else []
        except (ValueError, SyntaxError):
            return []

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self.root / "audio" / self.split / str(row["audio_filename"])
        wav, sr = load_audio(path, mono=True)
        if sr != self.feat.sample_rate:
            import torchaudio
            wav = torchaudio.functional.resample(wav, sr, self.feat.sample_rate)
        wav = fix_length(wav, self.target_len, random_crop=self.train)
        target = row[self.label_cols].to_numpy(dtype=np.float32)
        return wav, torch.from_numpy(target)

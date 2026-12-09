"""ESC-50: 2000 clips of 5 s, 50 environmental classes, 5 official folds.

Added to answer the project catalogue, which lists ESC-50 alongside
UrbanSound8K and SONYC-UST. It is a useful third point on the benchmark
axis: where UrbanSound8K has 10 classes and ~8700 clips, ESC-50 has 50
classes and only 2000, so each class carries just 40 examples. If the
study's central claim is right -- that evaluation variance swamps the
architectural effect -- then ESC-50 should show it even more sharply,
because 40 clips per class makes every fold estimate noisier still.

Like UrbanSound8K the fold assignment is given by the authors and must not
be reshuffled: the five clips cut from one Freesound recording share a fold,
so a random split leaks near-duplicates into the test set.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

from ..features import FeatureConfig, fix_length
from .audio_io import load_audio


class ESC50(Dataset):
    """Returns (waveform[1, T], target[int64]) for single-label training."""

    multi_label = False

    def __init__(
        self,
        root: str | Path,
        folds: Sequence[int],
        feat: FeatureConfig | None = None,
        train: bool = False,
        metadata: str | Path | None = None,
    ):
        self.root = Path(root)
        self.feat = feat or FeatureConfig()
        self.train = train
        self.target_len = int(self.feat.clip_seconds * self.feat.sample_rate)

        meta_path = Path(metadata) if metadata else self.root / "meta" / "esc50.csv"
        if not meta_path.exists():
            raise FileNotFoundError(
                "ESC-50 metadata not found at %s. Run "
                "`python scripts/download_data.py --dataset esc50`." % meta_path
            )
        df = pd.read_csv(meta_path)
        # Class ids are fixed by sorting the category names, so the ordering is
        # identical no matter which folds are loaded.
        self.classes: List[str] = sorted(df["category"].unique().tolist())
        self._index = {c: i for i, c in enumerate(self.classes)}
        self.df = df[df["fold"].isin(list(folds))].reset_index(drop=True)
        self.folds = list(folds)
        self._resamplers: dict[int, torchaudio.transforms.Resample] = {}

    def __len__(self) -> int:
        return len(self.df)

    def class_counts(self) -> "pd.Series":
        return self.df["category"].value_counts().reindex(self.classes).fillna(0).astype(int)

    def _resample(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.feat.sample_rate:
            return wav
        if sr not in self._resamplers:
            self._resamplers[sr] = torchaudio.transforms.Resample(sr, self.feat.sample_rate)
        return self._resamplers[sr](wav)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        wav, sr = load_audio(self.root / "audio" / str(row["filename"]), mono=True)
        wav = self._resample(wav, sr)
        wav = fix_length(wav, self.target_len, random_crop=self.train)
        return wav, torch.tensor(self._index[row["category"]], dtype=torch.long)


def esc50_fold_split(test_fold: int, val_fold: int | None = None):
    """Authors' protocol: one fold tests, one validates, the other three train."""
    if not 1 <= test_fold <= 5:
        raise ValueError("test_fold must be in 1..5")
    if val_fold is None:
        val_fold = test_fold % 5 + 1
    if val_fold == test_fold:
        raise ValueError("val_fold must differ from test_fold")
    train = [f for f in range(1, 6) if f not in (test_fold, val_fold)]
    return train, [val_fold], [test_fold]

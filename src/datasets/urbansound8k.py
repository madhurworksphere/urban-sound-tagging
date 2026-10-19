"""UrbanSound8K: 8732 clips (<=4 s), 10 single-label classes, 10 official folds.

The 10-fold split is *pre-defined by the dataset authors* and must not be
reshuffled -- clips cut from the same Freesound recording live in the same fold,
so a random split leaks near-duplicates into the test set and inflates accuracy
by several points. We therefore always partition by `fold`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd
import torch
import torchaudio
from torch.utils.data import Dataset

from ..features import FeatureConfig, fix_length
from .audio_io import load_audio

US8K_CLASSES: List[str] = [
    "air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
    "engine_idling", "gun_shot", "jackhammer", "siren", "street_music",
]


class UrbanSound8K(Dataset):
    """Returns (waveform[1, T], target[int64]) for single-label training."""

    multi_label = False
    classes = US8K_CLASSES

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

        meta_path = Path(metadata) if metadata else self.root / "metadata" / "UrbanSound8K.csv"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"UrbanSound8K metadata not found at {meta_path}. "
                "Download from https://urbansounddataset.weebly.com/urbansound8k.html "
                "and point --data-root at the extracted folder."
            )
        df = pd.read_csv(meta_path)
        self.df = df[df["fold"].isin(list(folds))].reset_index(drop=True)
        self.folds = list(folds)
        self._resamplers: dict[int, torchaudio.transforms.Resample] = {}

    def __len__(self) -> int:
        return len(self.df)

    def class_counts(self) -> "pd.Series":
        return self.df["class"].value_counts().reindex(US8K_CLASSES).fillna(0).astype(int)

    def _resample(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
        if sr == self.feat.sample_rate:
            return wav
        if sr not in self._resamplers:
            self._resamplers[sr] = torchaudio.transforms.Resample(sr, self.feat.sample_rate)
        return self._resamplers[sr](wav)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        path = self.root / "audio" / f"fold{int(row['fold'])}" / str(row["slice_file_name"])
        wav, sr = load_audio(path, mono=True)
        wav = self._resample(wav, sr)
        wav = fix_length(wav, self.target_len, random_crop=self.train)
        return wav, torch.tensor(int(row["classID"]), dtype=torch.long)


def us8k_fold_split(test_fold: int, val_fold: int | None = None) -> tuple[list[int], list[int], list[int]]:
    """Standard protocol: one fold tests, one validates, the remaining eight train."""
    if not 1 <= test_fold <= 10:
        raise ValueError("test_fold must be in 1..10")
    if val_fold is None:
        val_fold = test_fold % 10 + 1
    if val_fold == test_fold:
        raise ValueError("val_fold must differ from test_fold")
    train = [f for f in range(1, 11) if f not in (test_fold, val_fold)]
    return train, [val_fold], [test_fold]

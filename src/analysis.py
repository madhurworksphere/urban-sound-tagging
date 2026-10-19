"""Diagnostics that answer *where* a model's advantage comes from (objective O4).

The headline metric on SONYC-UST is an average over a population that is mostly
easy: many clips carry a single dominant source. If a CNN-Transformer hybrid
helps at all, the stated reason is long-range temporal modelling and source
separation, so the gain should be concentrated in the clips where several
sources overlap. This module splits the evaluation set on that axis and scores
each subset separately, so the claim can be tested rather than asserted.
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .metrics import multi_label_metrics


def cooccurrence_split(y_true: np.ndarray, threshold: float = 0.5) -> Dict[str, np.ndarray]:
    """Boolean masks over clips, by how many tags are simultaneously active."""
    active = (y_true >= threshold).sum(axis=1)
    return {
        "all": np.ones(len(active), dtype=bool),
        "silent": active == 0,
        "single_tag": active == 1,
        "cooccurring": active >= 2,
        "dense_3plus": active >= 3,
    }


def subset_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    classes: Sequence[str],
    fixed_thresholds: np.ndarray | None = None,
    min_clips: int = 25,
) -> Dict[str, Dict]:
    """Metrics per co-occurrence subset.

    A subset with fewer than `min_clips` clips is reported with its count but no
    metrics: average precision over a handful of clips is too noisy to compare,
    and reporting it anyway is how spurious findings get published.
    """
    out: Dict[str, Dict] = {}
    for name, mask in cooccurrence_split(y_true).items():
        n = int(mask.sum())
        if name == "silent":
            # No positives: AP is undefined. Report the false-alarm rate instead.
            if n:
                scores = 1.0 / (1.0 + np.exp(-np.clip(logits[mask], -30, 30)))
                thr = fixed_thresholds if fixed_thresholds is not None else 0.5
                out[name] = {"n_clips": n,
                             "false_alarm_rate": float((scores >= thr).mean())}
            continue
        if n < min_clips:
            out[name] = {"n_clips": n, "note": "too few clips to score reliably"}
            continue
        m = multi_label_metrics(y_true[mask], logits[mask], classes,
                                fixed_thresholds=fixed_thresholds,
                                tune_thresholds=False)
        out[name] = {"n_clips": n, "macro_auprc": m["macro_auprc"],
                     "micro_auprc": m["micro_auprc"], "macro_f1": m["macro_f1"],
                     "per_class_ap": m["per_class_ap"]}
    return out


def compare_subsets(baseline: Dict, candidate: Dict, key: str = "macro_auprc") -> Dict[str, float]:
    """Candidate minus baseline on each subset, for the O4 table."""
    deltas = {}
    for name in candidate:
        if key in candidate.get(name, {}) and key in baseline.get(name, {}):
            deltas[name] = float(candidate[name][key] - baseline[name][key])
    return deltas


def label_statistics(y_true: np.ndarray, classes: Sequence[str], threshold: float = 0.5) -> Dict:
    """Class distribution and co-occurrence, for the dataset-description section."""
    y = (y_true >= threshold).astype(int)
    n = len(y)
    counts = y.sum(axis=0)
    active = y.sum(axis=1)
    cooc = (y.T @ y).astype(int)      # cooc[i, j] = clips where i and j co-occur
    return {
        "n_clips": int(n),
        "per_class_positives": {c: int(counts[i]) for i, c in enumerate(classes)},
        "per_class_prevalence": {c: float(counts[i] / max(n, 1)) for i, c in enumerate(classes)},
        "imbalance_ratio": float(counts.max() / max(counts.min(), 1)),
        "tags_per_clip_mean": float(active.mean()),
        "clips_with_no_tag": int((active == 0).sum()),
        "clips_single_tag": int((active == 1).sum()),
        "clips_cooccurring": int((active >= 2).sum()),
        "cooccurrence_matrix": cooc.tolist(),
        "classes": list(classes),
    }

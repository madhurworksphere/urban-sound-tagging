"""Evaluation metrics for both task formulations.

Single-label (UrbanSound8K): accuracy, macro-F1, per-class F1, confusion matrix.
Macro-F1 is the headline rather than accuracy because the 10 classes are not
equally frequent and gun_shot / car_horn are the minority classes we care about.

Multi-label (SONYC-UST): the DCASE 2020 Task 5 metrics -- micro-AUPRC (the
official ranking metric), macro-AUPRC (mean average precision over classes), and
micro/macro F1 at a fixed 0.5 threshold, plus a tuned-threshold macro-F1 so the
operating point of a deployed detector can be reported honestly.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def single_label_metrics(y_true: np.ndarray, logits: np.ndarray, classes: Sequence[str]) -> Dict:
    y_pred = logits.argmax(axis=1)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(classes)), zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                "support": int(support[i])}
            for i, c in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=np.arange(len(classes))
        ).tolist(),
        "classes": list(classes),
    }


def multi_label_metrics(
    y_true: np.ndarray,
    logits: np.ndarray,
    classes: Sequence[str],
    threshold: float = 0.5,
    tune_thresholds: bool = True,
    fixed_thresholds: np.ndarray | None = None,
) -> Dict:
    """If `fixed_thresholds` is given (fitted on validation), it is *applied*
    rather than re-fitted. Tuning thresholds on the split you then score is
    optimistic by construction, so the test call must always pass them in."""
    y_true = (y_true >= 0.5).astype(int)
    scores = _sigmoid(logits)
    present = y_true.sum(axis=0) > 0          # AP is undefined for an absent class

    per_class_ap = {}
    for i, c in enumerate(classes):
        per_class_ap[c] = float(average_precision_score(y_true[:, i], scores[:, i])) if present[i] else float("nan")
    macro_auprc = float(np.nanmean([v for v in per_class_ap.values() if not np.isnan(v)]))
    micro_auprc = float(average_precision_score(y_true.ravel(), scores.ravel()))

    y_pred = (scores >= threshold).astype(int)
    out = {
        "micro_auprc": micro_auprc,
        "macro_auprc": macro_auprc,
        "map": macro_auprc,
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "threshold": threshold,
        "per_class_ap": per_class_ap,
        "classes": list(classes),
    }
    try:
        out["macro_auc"] = float(roc_auc_score(y_true[:, present], scores[:, present], average="macro"))
    except ValueError:
        out["macro_auc"] = float("nan")

    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0, labels=np.arange(len(classes))
    )
    out["per_class"] = {
        c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
            "support": int(support[i]), "ap": per_class_ap[c]}
        for i, c in enumerate(classes)
    }

    if fixed_thresholds is not None:
        thr = np.asarray(fixed_thresholds, dtype=float)
        out["thresholds_fitted_on"] = "validation"
    elif tune_thresholds:
        thr, _ = _tune_thresholds(y_true, scores)
        out["thresholds_fitted_on"] = "this split (optimistic -- validation use only)"
    else:
        thr = None

    if thr is not None:
        y_pred_t = (scores >= thr[None, :]).astype(int)
        out["tuned_thresholds"] = {c: float(thr[i]) for i, c in enumerate(classes)}
        out["macro_f1_tuned"] = float(f1_score(y_true, y_pred_t, average="macro", zero_division=0))
        out["micro_f1_tuned"] = float(f1_score(y_true, y_pred_t, average="micro", zero_division=0))
    return out


def _tune_thresholds(y_true: np.ndarray, scores: np.ndarray, grid: np.ndarray | None = None):
    """Per-class threshold maximising F1. Must be fitted on validation, not test."""
    grid = np.arange(0.05, 0.96, 0.05) if grid is None else grid
    best_thr = np.full(y_true.shape[1], 0.5)
    best_f1 = np.zeros(y_true.shape[1])
    for i in range(y_true.shape[1]):
        for t in grid:
            f = f1_score(y_true[:, i], (scores[:, i] >= t).astype(int), zero_division=0)
            if f > best_f1[i]:
                best_f1[i], best_thr[i] = f, t
    return best_thr, best_f1


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def summarise_runs(runs: List[Dict], keys: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Mean and sample standard deviation across seeds/folds, for the report tables."""
    out = {}
    for k in keys:
        vals = [r[k] for r in runs if k in r and r[k] == r[k]]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        out[k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "n": int(arr.size),
            "values": arr.tolist(),
        }
    return out

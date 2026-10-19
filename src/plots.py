"""Report figures. Everything is written as vector PDF so it drops straight into
the LaTeX document, with axis labels, units and captions set here rather than
patched on afterwards.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.size": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.constrained_layout.use": True,
    "savefig.bbox": "tight",
})


def _prep(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_confusion_matrix(cm: np.ndarray, classes: Sequence[str], path, normalise: bool = True):
    path = _prep(path)
    cm = np.asarray(cm, dtype=float)
    if normalise:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-9)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalise else None)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.grid(False)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, ("%.2f" % cm[i, j]) if normalise else str(int(cm[i, j])),
                    ha="center", va="center", fontsize=6,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, label="Recall" if normalise else "Count")
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_per_class_bar(classes: Sequence[str], values: Sequence[float], ylabel: str, path,
                       baseline: Sequence[float] | None = None,
                       labels: tuple[str, str] = ("Hybrid", "CNN baseline")):
    path = _prep(path)
    x = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    if baseline is None:
        ax.bar(x, values, color="#3b6ea5")
    else:
        w = 0.4
        ax.bar(x - w / 2, baseline, w, label=labels[1], color="#9ab8d4")
        ax.bar(x + w / 2, values, w, label=labels[0], color="#3b6ea5")
        ax.legend(frameon=False)
    ax.set_xticks(x, classes, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_accuracy_vs_cost(points: Dict[str, Dict[str, float]], path,
                          x_key: str = "latency_ms_mean", y_key: str = "micro_auprc",
                          x_label: str = "CPU latency per 10 s clip (ms, 1 thread)",
                          y_label: str = "Micro-AUPRC",
                          budget: float | None = None):
    """The central figure of the reframed study: quality against deployment cost.

    Each point is one model; the error bar is the standard deviation over seeds.
    A vertical line marks the real-time budget of the target sensor node.
    """
    path = _prep(path)
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    for name, p in points.items():
        ax.errorbar(p[x_key], p[y_key],
                    yerr=p.get(y_key + "_std", 0.0), xerr=p.get(x_key + "_std", 0.0),
                    fmt="o", capsize=2, markersize=5)
        ax.annotate(name, (p[x_key], p[y_key]), textcoords="offset points",
                    xytext=(5, 4), fontsize=7)
    if budget is not None:
        ax.axvline(budget, ls="--", lw=1, color="crimson")
        ax.text(budget, ax.get_ylim()[0], " real-time budget", color="crimson",
                fontsize=7, va="bottom")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_training_curves(history, path, keys=("train_loss", "val_score")):
    path = _prep(path)
    epochs = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(4.6, 2.8))
    ax1.plot(epochs, [h[keys[0]] for h in history], color="#3b6ea5", label=keys[0])
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training loss", color="#3b6ea5")
    ax2 = ax1.twinx()
    ax2.plot(epochs, [h[keys[1]] for h in history], color="#c1553b", label=keys[1])
    ax2.set_ylabel("Validation score", color="#c1553b")
    ax2.grid(False)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_attention(attn: np.ndarray, path, clip_seconds: float = 10.0):
    """Pooling attention over time for one clip -- the qualitative evidence that
    the transformer is selecting the event frames rather than averaging."""
    path = _prep(path)
    t = np.linspace(0, clip_seconds, len(attn))
    fig, ax = plt.subplots(figsize=(4.6, 1.9))
    ax.fill_between(t, attn, color="#3b6ea5", alpha=0.6)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Pooling weight")
    ax.set_xlim(0, clip_seconds)
    fig.savefig(path)
    plt.close(fig)
    return path

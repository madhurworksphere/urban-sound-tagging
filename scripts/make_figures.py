"""Report figures built from the measured 5-fold results.

    python scripts/make_figures.py --results results_5fold

Writes into report/figures/:
    fold_variance.pdf     the headline: fold difficulty dwarfs the architecture effect
    paired_diff.pdf       per-fold paired differences with the 95% CI
    confusion_matrix.pdf  row-normalised, best hybrid fold
    per_class_f1.pdf      per-class F1, hybrid vs CNN, averaged over folds
    attention_entropy.pdf how far the pooling attention is from uniform
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                     "figure.constrained_layout.use": True, "savefig.bbox": "tight"})

COLORS = {"cnn": "#3b6ea5", "hybrid": "#c1553b", "hybrid_noattn": "#4f9153"}
LABEL = {"cnn": "CNN baseline", "hybrid": "CNN--Transformer",
         "hybrid_noattn": "Hybrid, attention ablated"}


def load(results: str):
    runs = defaultdict(dict)
    for f in sorted(glob.glob(str(ROOT / results / "*" / "metrics.json"))):
        j = json.load(open(f, encoding="utf-8"))
        runs[j["config"]["model"]][j["config"]["data"]["test_fold"]] = j
    return runs


def fig_fold_variance(runs, out: Path):
    """The central figure: every architecture rises and falls together with the
    fold, and the gaps between architectures are small next to that swing."""
    folds = sorted(next(iter(runs.values())).keys())
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    for m in ("cnn", "hybrid_noattn", "hybrid"):
        if m not in runs:
            continue
        y = [runs[m][f]["test"]["macro_f1"] for f in folds]
        ax.plot(folds, y, "o-", color=COLORS[m], label=LABEL[m], markersize=5)
    means = [np.mean([runs[m][f]["test"]["macro_f1"] for m in runs]) for f in folds]
    ax.plot(folds, means, "k--", lw=1, alpha=0.5, label="Fold mean")
    ax.set_xticks(folds)
    ax.set_xlabel("UrbanSound8K test fold")
    ax.set_ylabel("Macro-F1")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.annotate("", xy=(folds[0] - 0.28, max(means)), xytext=(folds[0] - 0.28, min(means)),
                arrowprops=dict(arrowstyle="<->", color="black", lw=1))
    ax.text(folds[0] - 0.22, (max(means) + min(means)) / 2,
            "fold spread\n%.1f pts" % (100 * (max(means) - min(means))),
            fontsize=7, va="center")
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_paired_diff(runs, sig: dict, out: Path):
    """Per-fold paired differences: the CI crosses zero for every pair."""
    comps = sig["comparisons"]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for i, c in enumerate(comps):
        d = np.array(list(c["per_fold_diff"].values())) * 100
        ax.scatter([i] * len(d), d, s=22, color="#6b6b70", zorder=3, alpha=0.8)
        lo, hi = c["ci95"][0] * 100, c["ci95"][1] * 100
        ax.plot([i, i], [lo, hi], lw=6, color="#9ab8d4", solid_capstyle="butt", zorder=2)
        ax.scatter([i], [c["mean_diff_b_minus_a"] * 100], marker="D", s=34,
                   color="#c1553b", zorder=4)
        ax.text(i, hi + 0.6, "p=%.2f" % c["ttest_p"], ha="center", fontsize=7)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(len(comps)),
                  ["%s\nvs %s" % (c["a"].replace("_", " "), c["b"].replace("_", " "))
                   for c in comps], fontsize=7)
    ax.set_ylabel("Macro-F1 difference (pts)")
    ax.set_title("Paired per-fold differences with 95% CI (all cross zero)", fontsize=9)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_confusion(runs, out: Path):
    from src.plots import plot_confusion_matrix
    best_f = max(runs["hybrid"], key=lambda f: runs["hybrid"][f]["test"]["macro_f1"])
    j = runs["hybrid"][best_f]
    return plot_confusion_matrix(np.array(j["test"]["confusion_matrix"]),
                                 j["classes"], out, normalise=True)


def fig_per_class(runs, out: Path):
    classes = next(iter(runs["cnn"].values()))["classes"]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    x = np.arange(len(classes))
    w = 0.27
    for k, m in enumerate(("cnn", "hybrid_noattn", "hybrid")):
        if m not in runs:
            continue
        vals = np.array([[runs[m][f]["test"]["per_class"][c]["f1"] for c in classes]
                         for f in runs[m]])
        ax.bar(x + (k - 1) * w, vals.mean(0), w, yerr=vals.std(0, ddof=1),
               capsize=2, label=LABEL[m], color=COLORS[m], error_kw={"lw": 0.7})
    ax.set_xticks(x, classes, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("F1 (mean $\\pm$ sd over 5 folds)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_attention(entropies: np.ndarray, out: Path):
    fig, ax = plt.subplots(figsize=(4.4, 2.6))
    ax.hist(entropies, bins=24, color="#3b6ea5", alpha=0.8)
    ax.axvline(1.0, color="crimson", ls="--", lw=1.2)
    ax.text(1.0, ax.get_ylim()[1] * 0.92, " uniform\n (= mean pooling)",
            color="crimson", fontsize=7, va="top", ha="right")
    ax.set_xlabel("Normalised entropy of the pooling attention")
    ax.set_ylabel("Clips")
    fig.savefig(out)
    plt.close(fig)
    return out


def attention_entropies(checkpoint: Path, n_clips: int = 120) -> np.ndarray:
    from src.inference import Classifier
    clf = Classifier(checkpoint, device="cpu")
    out = []
    for f in sorted(glob.glob(str(ROOT / "data/UrbanSound8K/audio/fold1/*.wav")))[:n_clips]:
        try:
            p = clf.predict_file(f)
        except Exception:
            continue
        if p.attention is None:
            continue
        a = p.attention / p.attention.sum()
        out.append(-(a * np.log(a + 1e-12)).sum() / np.log(len(a)))
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_5fold")
    ap.add_argument("--figdir", default="report/figures")
    ap.add_argument("--skip-attention", action="store_true")
    args = ap.parse_args()

    runs = load(args.results)
    if not runs:
        print("no results under %s" % args.results)
        return 1
    figdir = ROOT / args.figdir
    figdir.mkdir(parents=True, exist_ok=True)

    sig_path = ROOT / args.results / "significance.json"
    if not sig_path.exists():
        print("run scripts/significance.py first")
        return 1
    sig = json.load(open(sig_path, encoding="utf-8"))

    print("wrote", fig_fold_variance(runs, figdir / "fold_variance.pdf"))
    print("wrote", fig_paired_diff(runs, sig, figdir / "paired_diff.pdf"))
    print("wrote", fig_confusion(runs, figdir / "confusion_matrix.pdf"))
    print("wrote", fig_per_class(runs, figdir / "per_class_f1.pdf"))

    if not args.skip_attention:
        ck = ROOT / args.results / "us8k_hybrid_seed42_fold1" / "best.pt"
        if ck.exists():
            e = attention_entropies(ck)
            print("attention entropy: mean %.4f  min %.4f  (1.0 = uniform)"
                  % (e.mean(), e.min()))
            print("wrote", fig_attention(e, figdir / "attention_entropy.pdf"))
            json.dump({"normalised_entropy_mean": float(e.mean()),
                       "normalised_entropy_min": float(e.min()),
                       "n_clips": int(len(e))},
                      open(ROOT / args.results / "attention_stats.json", "w"), indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())

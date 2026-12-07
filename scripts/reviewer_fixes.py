"""Recompute the analyses the first-level review flagged as unsound.

Two of the reviewer's points are fixable from data already on disk:

  Issue 3 -- the polyphony bins were nested. "Two or more" (1129 clips) contains
  "three or more" (754), so the reported 2.9 -> 2.4 -> 2.3 "monotonic narrowing"
  compared three overlapping subsets. This recomputes a true partition:
  exactly 1, exactly 2, exactly 3, exactly 4 events.

  Issue 5 -- attention entropy was measured on UrbanSound8K (4 s clips, 43
  tokens) but used to interpret the 10 s polyphonic results (107 tokens). This
  measures it on US8K-Poly, on the model the claim is actually about.

Usage:  python scripts/reviewer_fixes.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.metrics import multi_label_metrics  # noqa: E402

RUNS = {"CNN baseline": "poly_cnn_seed42", "CNN--Transformer": "poly_hybrid_seed42"}


def exact_polyphony_table():
    """Macro-AUPRC on a true partition of the evaluation set by event count."""
    ann = pd.read_csv(ROOT / "data/us8k-poly/annotations.csv")
    test = ann[ann.split == "test"].reset_index(drop=True)
    n_events = test["n_events"].to_numpy()

    out = {}
    for label, run in RUNS.items():
        npz = np.load(ROOT / "results_poly" / run / "predictions_test.npz")
        y, logits = npz["y_true"], npz["logits"]
        if len(y) != len(n_events):
            raise SystemExit("prediction rows (%d) != manifest rows (%d); the "
                             "evaluation order cannot be assumed" % (len(y), len(n_events)))
        classes = json.load(open(ROOT / "results_poly" / run / "metrics.json",
                                 encoding="utf-8"))["classes"]
        row = {}
        for k in (1, 2, 3, 4):
            m = n_events == k
            if m.sum() < 25:
                row[k] = (int(m.sum()), float("nan"))
                continue
            r = multi_label_metrics(y[m], logits[m], classes, tune_thresholds=False)
            row[k] = (int(m.sum()), r["macro_auprc"])
        allr = multi_label_metrics(y, logits, classes, tune_thresholds=False)
        row["all"] = (len(y), allr["macro_auprc"])
        out[label] = row

    print("Exact polyphony partition (macro-AUPRC)\n")
    print("%-14s %7s %10s %10s %8s" % ("Subset", "Clips", "CNN", "Hybrid", "Delta"))
    rows = []
    for k in (1, 2, 3, 4, "all"):
        n = out["CNN baseline"][k][0]
        a = out["CNN baseline"][k][1]
        b = out["CNN--Transformer"][k][1]
        name = "All clips" if k == "all" else "Exactly %d" % k
        print("%-14s %7d %10.4f %10.4f %+8.1f" % (name, n, a, b, 100 * (b - a)))
        rows.append({"subset": name, "clips": n, "cnn": a, "hybrid": b,
                     "delta_pts": 100 * (b - a)})
    return rows


def poly_attention_entropy(n_clips: int = 150):
    """Normalised entropy of the pooling attention, measured on US8K-Poly."""
    from src.inference import Classifier

    ck = ROOT / "results_poly/poly_hybrid_seed42/best.pt"
    clf = Classifier(ck, device="cpu")
    files = sorted((ROOT / "data/us8k-poly/audio/test").glob("*.wav"))[:n_clips]
    ents, peaks, ntok = [], [], 0
    for f in files:
        p = clf.predict_file(f)
        if p.attention is None:
            continue
        a = p.attention / p.attention.sum()
        ntok = len(a)
        ents.append(float(-(a * np.log(a + 1e-12)).sum() / np.log(len(a))))
        peaks.append(float(a.max() * len(a)))
    e = np.array(ents)
    print("\nPooling attention on US8K-Poly (%d clips, %d tokens each)" % (len(e), ntok))
    print("  normalised entropy: mean %.4f  min %.4f   (1.0 = uniform)"
          % (e.mean(), e.min()))
    print("  peak / uniform    : mean %.3f  max %.3f" % (np.mean(peaks), np.max(peaks)))
    return {"n_clips": int(len(e)), "n_tokens": ntok,
            "entropy_mean": float(e.mean()), "entropy_min": float(e.min()),
            "peak_ratio_mean": float(np.mean(peaks))}


def main() -> int:
    rows = exact_polyphony_table()
    att = poly_attention_entropy()
    out = ROOT / "results_poly" / "reviewer_fixes.json"
    out.write_text(json.dumps({"exact_polyphony": rows, "poly_attention": att},
                              indent=2), encoding="utf-8")
    print("\nwrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

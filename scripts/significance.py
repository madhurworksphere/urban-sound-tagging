"""Paired significance testing across folds.

The architectures are evaluated on the *same* folds, so the comparison is paired
and must be tested that way: fold difficulty varies by more than 15 macro-F1
points across UrbanSound8K, and an unpaired test throws that shared variance
away. We report the paired mean difference with a 95% CI, a paired t-test, and
the exact Wilcoxon signed-rank test (which does not assume normality and is the
honest choice at n=5).

    python scripts/significance.py --results results_5fold --metric macro_f1
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def load(results: str, metric: str):
    runs = defaultdict(dict)
    for f in sorted(glob.glob(str(ROOT / results / "*" / "metrics.json"))):
        j = json.load(open(f, encoding="utf-8"))
        model = j["config"]["model"]
        fold = j["config"]["data"].get("test_fold")
        runs[model][fold] = j["test"][metric]
    return runs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_5fold")
    ap.add_argument("--metric", default="macro_f1")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default=None,
                    help="defaults to <results>/significance.json")
    args = ap.parse_args()
    if args.out is None:
        # A fixed default once let an ESC-50 run overwrite the UrbanSound8K file.
        args.out = str(Path(args.results) / "significance.json")

    runs = load(args.results, args.metric)
    if len(runs) < 2:
        print("need at least two models to compare")
        return 1

    print("metric: %s\n" % args.metric)
    print("%-16s %8s %8s %8s   per-fold" % ("model", "mean", "std", "n"))
    for m, byfold in sorted(runs.items()):
        v = np.array([byfold[k] for k in sorted(byfold)])
        print("%-16s %8.4f %8.4f %8d   %s"
              % (m, v.mean(), v.std(ddof=1), len(v), np.round(v, 4).tolist()))

    # Fold difficulty: the variance the pairing removes.
    folds = sorted(set(itertools.chain.from_iterable(v.keys() for v in runs.values())))
    fold_means = {f: np.mean([runs[m][f] for m in runs if f in runs[m]]) for f in folds}
    spread = max(fold_means.values()) - min(fold_means.values())
    print("\nfold difficulty (mean over models): %s" %
          {f: round(v, 3) for f, v in fold_means.items()})
    print("spread across folds: %.4f  (this is what the pairing removes)" % spread)

    out = {"metric": args.metric, "per_model": {}, "comparisons": [],
           "fold_means": {str(k): float(v) for k, v in fold_means.items()},
           "fold_spread": float(spread)}
    for m, byfold in runs.items():
        v = np.array([byfold[k] for k in sorted(byfold)])
        out["per_model"][m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)),
                               "n": int(len(v)),
                               "per_fold": {str(k): float(byfold[k]) for k in sorted(byfold)}}

    print("\npaired comparisons")
    print("%-30s %9s %19s %8s %9s %7s" %
          ("comparison", "mean diff", "95% CI", "t p", "wilcoxon", "verdict"))
    for a, b in itertools.combinations(sorted(runs), 2):
        common = sorted(set(runs[a]) & set(runs[b]))
        if len(common) < 3:
            continue
        va = np.array([runs[a][f] for f in common])
        vb = np.array([runs[b][f] for f in common])
        d = vb - va                                  # positive => b better
        n = len(d)
        mean_d = d.mean()
        se = d.std(ddof=1) / np.sqrt(n)
        tcrit = stats.t.ppf(1 - args.alpha / 2, n - 1)
        lo, hi = mean_d - tcrit * se, mean_d + tcrit * se
        t_p = stats.ttest_rel(vb, va).pvalue
        try:
            w_p = stats.wilcoxon(vb, va, zero_method="wilcox", alternative="two-sided").pvalue
        except ValueError:
            w_p = float("nan")
        sig = t_p < args.alpha and w_p < args.alpha
        verdict = "differ" if sig else "n.s."
        print("%-30s %+9.4f  [%+.4f,%+.4f] %8.3f %9.3f %7s"
              % ("%s vs %s" % (a, b), mean_d, lo, hi, t_p, w_p, verdict))
        out["comparisons"].append({
            "a": a, "b": b, "n_folds": n, "mean_diff_b_minus_a": float(mean_d),
            "ci95": [float(lo), float(hi)], "ttest_p": float(t_p),
            "wilcoxon_p": float(w_p), "significant": bool(sig),
            "per_fold_diff": {str(f): float(x) for f, x in zip(common, d)},
        })

    # How many folds would be needed to resolve the largest observed effect?
    print("\npower: folds needed to detect the observed effect at alpha=%.2f, power=0.8"
          % args.alpha)
    for c in out["comparisons"]:
        d = np.array(list(c["per_fold_diff"].values()))
        sd = d.std(ddof=1)
        if sd == 0 or c["mean_diff_b_minus_a"] == 0:
            continue
        eff = abs(c["mean_diff_b_minus_a"]) / sd
        n_needed = (2.8 / eff) ** 2 if eff > 0 else float("inf")
        print("  %-28s effect d=%.2f -> about %d folds"
              % ("%s vs %s" % (c["a"], c["b"]), eff, int(np.ceil(n_needed))))
        c["cohens_d"] = float(eff)
        c["folds_needed_for_power_0.8"] = int(np.ceil(n_needed))

    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(ROOT / args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print("\nwrote %s" % (ROOT / args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

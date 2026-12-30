"""Learning-rate sensitivity sweep -- turning an anecdote into a figure.

The study found that changing only the learning rate moved one architecture by
8.3 macro-F1 points, six times the architectural effect it was trying to
measure. That observation currently rests on two points on one fold. This
sweep measures the full curve for every architecture, so the claim "the recipe
dominates the architecture" becomes a plotted result rather than a remark.

It also answers a question a reviewer will ask: is the hybrid simply more
sensitive to tuning than the CNN? If the curves have different widths, that is
itself a finding about which architecture is safer to deploy.

    python scripts/lr_sweep.py --fold 1 --epochs 20          # queue the runs
    python scripts/lr_sweep.py --collect                     # table + figure
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LRS = [1e-4, 3e-4, 1e-3, 3e-3]
MODELS = ["cnn", "hybrid", "hybrid_noattn", "hybrid_ffn", "hybrid_ffn512"]
OUT = "results_lrsweep"


def tag_for(lr: float) -> str:
    return "_lr%s" % ("%.0e" % lr).replace("-0", "").replace("-", "").replace("+", "")


def run(args) -> int:
    py = sys.executable
    jobs = [(m, lr) for m in args.models for lr in args.lrs]
    print("%d runs queued (%d models x %d learning rates)\n"
          % (len(jobs), len(args.models), len(args.lrs)))
    for i, (model, lr) in enumerate(jobs, 1):
        print("[%d/%d] %s @ lr=%g" % (i, len(jobs), model, lr), flush=True)
        cmd = [py, "scripts/run_queue.py", "--config", "configs/us8k_gpu.yaml",
               "--models", model, "--folds", str(args.fold),
               "--epochs", str(args.epochs), "--lr", str(lr),
               "--tag-suffix", tag_for(lr), "--out", OUT]
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc != 0:
            print("  run failed (exit %d); continuing" % rc)
    return 0


def collect(args) -> int:
    rows = defaultdict(dict)
    for f in sorted(glob.glob(str(ROOT / OUT / "*" / "metrics.json"))):
        j = json.load(open(f, encoding="utf-8"))
        model = j["config"]["model"]
        lr = j["config"]["train"]["lr"]
        rows[model][lr] = j["test"]["macro_f1"]
    if not rows:
        print("no runs found under %s -- queue them first" % OUT)
        return 1

    lrs = sorted({lr for v in rows.values() for lr in v})
    print("Macro-F1 by learning rate (UrbanSound8K fold %d)\n" % args.fold)
    header = "%-16s" % "model" + "".join("%10.0e" % lr for lr in lrs) + "%10s" % "spread"
    print(header)
    spreads = {}
    for m in sorted(rows):
        vals = [rows[m].get(lr) for lr in lrs]
        present = [v for v in vals if v is not None]
        spread = (max(present) - min(present)) if len(present) > 1 else float("nan")
        spreads[m] = spread
        cells = "".join("%10s" % ("%.4f" % v if v is not None else "--") for v in vals)
        print("%-16s%s%10.4f" % (m, cells, spread))

    print("\nLargest within-architecture spread: %.1f points"
          % (100 * max(s for s in spreads.values() if s == s)))
    print("For comparison, the between-architecture difference measured in the "
          "main study is 1.3 points.")

    # Figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "font.family": "serif",
                         "figure.constrained_layout.use": True})
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    marks = ["o", "s", "^", "D"]
    for i, m in enumerate(sorted(rows)):
        xs = [lr for lr in lrs if rows[m].get(lr) is not None]
        ys = [rows[m][lr] for lr in xs]
        ax.plot(xs, ys, marker=marks[i % len(marks)], label=m.replace("_", " "),
                color="black", linestyle=["-", "--", ":", "-."][i % 4], markersize=5)
    ax.set_xscale("log")
    ax.set_xlabel("Peak learning rate (log scale)")
    ax.set_ylabel("Macro-F1")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    figpath = ROOT / "report" / "figures" / "lr_sensitivity.pdf"
    figpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figpath)
    plt.close(fig)
    print("wrote %s" % figpath)

    json.dump({m: {str(k): v for k, v in d.items()} for m, d in rows.items()},
              open(ROOT / OUT / "lr_sweep.json", "w"), indent=2)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--lrs", nargs="+", type=float, default=LRS)
    args = ap.parse_args()
    return collect(args) if args.collect else run(args)


if __name__ == "__main__":
    sys.exit(main())

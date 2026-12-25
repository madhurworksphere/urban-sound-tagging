"""Pick an architecture's learning rate from a pilot, on validation data only.

Every arm's rate was chosen the same way: train it at each candidate rate on
UrbanSound8K fold 1 for 50 epochs, then keep the rate whose best checkpoint has
the higher validation macro-F1. Test scores are printed for the record but play
no part in the choice.

    python scripts/select_lr.py results_conformer_lr --model hybrid_conformer
    python scripts/select_lr.py results --model hybrid --epochs 50   # original pilot

With --write, the choice is saved as selected_lr_<model>.json in the results
folder, so the rate used by later runs is traceable to the pilot.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def candidates(folder: str, model: str, fold: int, seed: int, epochs: int):
    rows = []
    for path in sorted(glob.glob(os.path.join(ROOT, folder, "*", "metrics.json"))):
        with open(path, encoding="utf-8") as fh:
            j = json.load(fh)
        cfg = j["config"]
        if (cfg.get("model") != model or cfg["data"].get("test_fold") != fold
                or j.get("seed") != seed or cfg["train"].get("epochs") != epochs):
            continue
        rows.append({"run": os.path.basename(os.path.dirname(path)),
                     "lr": float(cfg["train"]["lr"]),
                     "val_macro_f1": float(j["val"]["macro_f1"]),
                     "test_macro_f1": float(j["test"]["macro_f1"]),
                     "best_epoch": j.get("best_epoch")})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="results folder holding the pilot runs")
    ap.add_argument("--model", required=True)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    rows = candidates(args.folder, args.model, args.fold, args.seed, args.epochs)
    lrs = sorted({r["lr"] for r in rows})
    if len(rows) < 2 or len(lrs) != len(rows):
        print("need one finished pilot run per rate, found %d run(s) at rates %s"
              % (len(rows), lrs))
        return 1
    best = max(rows, key=lambda r: r["val_macro_f1"])
    for r in sorted(rows, key=lambda r: r["lr"]):
        print("%-40s lr=%-8g val macro-F1=%.4f  (test %.4f, best epoch %s)%s"
              % (r["run"], r["lr"], r["val_macro_f1"], r["test_macro_f1"],
                 r["best_epoch"], "   <- selected" if r is best else ""))
    if args.write:
        out = os.path.join(ROOT, args.folder, "selected_lr_%s.json" % args.model)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"model": args.model, "selected_lr": best["lr"],
                       "rule": "higher validation macro-F1 at the best checkpoint",
                       "fold": args.fold, "seed": args.seed, "epochs": args.epochs,
                       "candidates": rows}, fh, indent=2)
        print("wrote %s" % out)
    print("SELECTED_LR %g" % best["lr"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

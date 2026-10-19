"""Run the full experiment grid and collect the results the report needs.

UrbanSound8K is evaluated with the mandatory 10-fold protocol; SONYC-UST is
evaluated over several seeds. Every arm is trained with the same recipe, so the
mean +- std tables in the report compare models, not recipes.

    python scripts/run_experiments.py --suite us8k   --models cnn hybrid
    python scripts/run_experiments.py --suite sonyc  --models cnn hybrid hybrid_small hybrid_tiny --seeds 1 2 3
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SUITES = {
    "us8k": {"config": "configs/us8k_hybrid.yaml", "folds": list(range(1, 11)), "seeds": [42]},
    "sonyc": {"config": "configs/sonyc_hybrid.yaml", "folds": [None], "seeds": [1, 2, 3]},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=sorted(SUITES), required=True)
    ap.add_argument("--models", nargs="+", default=["cnn", "hybrid"])
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--folds", nargs="*", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    suite = SUITES[args.suite]
    seeds = args.seeds or suite["seeds"]
    folds = args.folds if args.folds is not None else suite["folds"]

    jobs = []
    for model in args.models:
        for seed in seeds:
            for fold in folds:
                cmd = [sys.executable, "-m", "src.train",
                       "--config", suite["config"], "--model", model, "--seed", str(seed)]
                if fold is not None:
                    cmd += ["--test-fold", str(fold)]
                if args.data_root:
                    cmd += ["--data-root", args.data_root]
                if args.epochs:
                    cmd += ["--epochs", str(args.epochs)]
                jobs.append(cmd)

    print("%d runs queued" % len(jobs))
    for i, cmd in enumerate(jobs, 1):
        print("[%d/%d] %s" % (i, len(jobs), " ".join(cmd)))
        if args.dry_run:
            continue
        rc = subprocess.call(cmd, cwd=ROOT)
        if rc != 0:
            print("run failed (exit %d); continuing with the rest" % rc)


if __name__ == "__main__":
    main()

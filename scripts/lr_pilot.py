"""The 50-epoch learning-rate selection pilot on UrbanSound8K fold 1 (seed 42).

Each of the baseline, the hybrid and the ablated arm was trained at 1e-3 and
3e-4 for its whole schedule; the rate with the higher validation macro-F1 is
the one the main experiments use. Test scores are printed for reference only.

    python scripts/lr_pilot.py            # table + results_lrpilot_full/lr_pilot.json
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = Path(os.environ.get("G2_ROOT") or ROOT)

# (arm, rate) -> run directory. Runs that completed their schedule the first
# time stay in results/; the three repeated without early stopping are in
# results_lrpilot_full/.
RUNS = {
    ("cnn", "1e-3"): "results/us8k_cnn_seed42_fold1",
    ("cnn", "3e-4"): "results/us8k_cnn_lr3e4_seed42_fold1",
    ("hybrid", "1e-3"): "results_lrpilot_full/us8k_hybrid_lr1e3_seed42_fold1",
    ("hybrid", "3e-4"): "results/us8k_hybrid_lr3e4_seed42_fold1",
    ("hybrid_noattn", "1e-3"): "results_lrpilot_full/us8k_hybrid_noattn_lr1e3_seed42_fold1",
    ("hybrid_noattn", "3e-4"): "results_lrpilot_full/us8k_hybrid_noattn_lr3e4_seed42_fold1",
}
LR = {"1e-3": 1e-3, "3e-4": 3e-4}


def main() -> int:
    rows, out = [], {}
    for (arm, rate), rel in RUNS.items():
        m = json.load(open(RES / rel / "metrics.json", encoding="utf-8"))
        cfg = m.get("config", {})
        epochs = cfg.get("epochs") or cfg.get("train", {}).get("epochs")
        lr = cfg.get("lr") or cfg.get("train", {}).get("lr")
        hist = m["history"]
        assert len(hist) == epochs == 50, "%s: %d of %s epochs" % (rel, len(hist), epochs)
        assert abs(float(lr) - LR[rate]) < 1e-12, "%s: lr %s, expected %s" % (rel, lr, rate)
        best = max(range(len(hist)), key=lambda i: hist[i].get("val_macro_f1", -1)) + 1
        rec = dict(arm=arm, rate=rate, val_macro_f1=m["val"]["macro_f1"],
                   test_macro_f1=m["test"]["macro_f1"], best_epoch=best, epochs=len(hist), run=rel)
        rows.append(rec)
        out.setdefault(arm, {})[rate] = rec

    print("Learning-rate selection pilot, UrbanSound8K fold 1, seed 42, 50 epochs\n")
    print("%-15s %-6s %9s %9s %6s" % ("arm", "rate", "val F1", "test F1", "best"))
    for r in rows:
        print("%-15s %-6s %9.4f %9.4f %6d" % (r["arm"], r["rate"], r["val_macro_f1"],
                                              r["test_macro_f1"], r["best_epoch"]))
    print()
    for arm, d in out.items():
        pick = max(d, key=lambda k: d[k]["val_macro_f1"])
        other = [k for k in d if k != pick][0]
        d["selected"] = pick
        print("%-15s selected %s  (validation %+.1f, test %+.1f points against %s)"
              % (arm, pick, 100 * (d[pick]["val_macro_f1"] - d[other]["val_macro_f1"]),
                 100 * (d[pick]["test_macro_f1"] - d[other]["test_macro_f1"]), other))
    dst = RES / "results_lrpilot_full" / "lr_pilot.json"
    json.dump(out, open(dst, "w", encoding="utf-8"), indent=2)
    print("wrote", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())

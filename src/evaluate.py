"""Evaluate a saved checkpoint and write the report-ready artefacts.

    python -m src.evaluate --checkpoint results/<run>/best.pt --plots
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .engine import collect_predictions
from .features import FeatureConfig
from .metrics import multi_label_metrics, single_label_metrics
from .models import build_model
from .plots import plot_confusion_matrix, plot_per_class_bar
from .profile_model import profile
from .train import build_loaders
from .utils import get_device, load_checkpoint, save_json, set_seed


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a trained checkpoint")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--plots", action="store_true", help="write confusion matrix / per-class figures")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = load_checkpoint(args.checkpoint)
    cfg, classes = ckpt["config"], ckpt["classes"]
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    set_seed(cfg["train"].get("seed", 42))
    device = get_device(args.device)

    feat = FeatureConfig(**cfg.get("features", {}))
    _, val_loader, test_loader, classes_built, multi_label, _ = build_loaders(cfg, feat)
    loader = test_loader if args.split == "test" else val_loader

    model = build_model(cfg["model"], feat=feat, n_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    y_true, logits = collect_predictions(model, loader, device)
    if multi_label:
        metrics = multi_label_metrics(y_true, logits, classes, threshold=args.threshold)
        headline = "micro_auprc"
    else:
        metrics = single_label_metrics(y_true.astype(int), logits, classes)
        headline = "macro_f1"
    cost = profile(model, feat, device="cpu")

    outdir = Path(args.out or Path(args.checkpoint).parent)
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / ("predictions_%s.npz" % args.split), y_true=y_true, logits=logits)
    save_json({"split": args.split, "metrics": metrics, "cost": cost},
              outdir / ("eval_%s.json" % args.split))

    print("%s: %s=%.4f  macro_f1=%.4f  params=%.2f M  latency=%.1f ms"
          % (args.split, headline, metrics[headline], metrics["macro_f1"],
             cost["params_m"], cost["latency_ms_mean"]))

    if args.plots:
        figdir = outdir / "figures"
        if not multi_label:
            plot_confusion_matrix(np.array(metrics["confusion_matrix"]), classes,
                                  figdir / "confusion_matrix.pdf", normalise=True)
        key = "ap" if multi_label else "f1"
        values = [metrics["per_class"][c][key] for c in classes]
        plot_per_class_bar(classes, values,
                           "Average precision" if multi_label else "F1",
                           figdir / ("per_class_%s.pdf" % key))
        print("figures ->", figdir)


if __name__ == "__main__":
    main()

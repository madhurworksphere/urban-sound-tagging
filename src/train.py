"""Train one arm of the comparison.

    python -m src.train --config configs/us8k_hybrid.yaml --test-fold 1
    python -m src.train --config configs/sonyc_hybrid.yaml
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .analysis import subset_metrics
from .datasets import build_dataset
from .datasets.urbansound8k import us8k_fold_split
from .datasets.esc50 import esc50_fold_split
from .engine import build_criterion, evaluate, selection_metric, train_one_epoch
from .features import FeatureConfig
from .models import build_model
from .profile_model import profile
from .utils import (
    count_parameters,
    get_device,
    load_config,
    save_checkpoint,
    save_json,
    set_seed,
    setup_logging,
)


def build_loaders(cfg: dict, feat: FeatureConfig):
    dcfg = cfg["data"]
    name = dcfg["name"].lower()
    common = {"root": dcfg["root"], "feat": feat}

    if name in {"us8k", "urbansound8k"}:
        train_folds, val_folds, test_folds = us8k_fold_split(
            dcfg["test_fold"], dcfg.get("val_fold")
        )
        train = build_dataset(name, folds=train_folds, train=True, **common)
        val = build_dataset(name, folds=val_folds, train=False, **common)
        test = build_dataset(name, folds=test_folds, train=False, **common)
        classes, multi_label, pos_weight = train.classes, False, None

    elif name in {"esc50", "esc-50"}:
        train_folds, val_folds, test_folds = esc50_fold_split(
            dcfg["test_fold"], dcfg.get("val_fold")
        )
        train = build_dataset(name, folds=train_folds, train=True, **common)
        val = build_dataset(name, folds=val_folds, train=False, **common)
        test = build_dataset(name, folds=test_folds, train=False, **common)
        classes, multi_label, pos_weight = train.classes, False, None

    elif name in {"sonyc", "sonyc-ust"}:
        tax = dcfg.get("taxonomy", "coarse")
        train = build_dataset(name, split="train", taxonomy=tax, train=True, **common)
        val = build_dataset(name, split="validate", taxonomy=tax, train=False, **common)
        try:
            test = build_dataset(name, split=dcfg.get("test_split", "test"),
                                 taxonomy=tax, train=False, **common)
        except ValueError:
            # v2.3 ships `validate` as the public evaluation split; the hidden test
            # split only exists for the DCASE submission server.
            test = val
        classes, multi_label = train.classes, True
        pos_weight = train.pos_weight() if dcfg.get("pos_weight", True) else None

    elif name in {"poly", "us8k-poly", "polyphonic"}:
        train = build_dataset(name, split="train", train=True, **common)
        val = build_dataset(name, split="validate", train=False, **common)
        test = build_dataset(name, split="test", train=False, **common)
        classes, multi_label = train.classes, True
        pos_weight = train.pos_weight() if dcfg.get("pos_weight", True) else None

    elif name == "synthetic":
        multi_label = bool(dcfg.get("multi_label", False))

        def mk(n, seed):
            return build_dataset(
                "synthetic", n_items=n, n_classes=dcfg.get("n_classes", 8),
                sample_rate=feat.sample_rate, clip_seconds=feat.clip_seconds,
                multi_label=multi_label, seed=seed,
            )

        train, val, test = mk(dcfg.get("n_train", 64), 0), mk(32, 1), mk(32, 2)
        classes, pos_weight = train.classes, None
    else:
        raise ValueError("unknown dataset '%s'" % name)

    tcfg = cfg["train"]
    workers = tcfg.get("num_workers", 0)

    def mk_loader(ds, shuffle):
        # Only the training loader gets workers. On Windows each worker is a
        # separate process that imports torch (~2.3 GB of commit), and with
        # persistent_workers the validation and test loaders would hold their
        # own sets alive for the whole run -- 6 processes instead of 2, which
        # exhausted the commit limit and killed an earlier run. Evaluation is a
        # few hundred clips at ~14 ms each, so in-process loading costs seconds.
        n = workers if shuffle else 0
        return DataLoader(
            ds, batch_size=tcfg["batch_size"], shuffle=shuffle, num_workers=n,
            pin_memory=torch.cuda.is_available(),
            drop_last=shuffle and len(ds) > tcfg["batch_size"],
            persistent_workers=n > 0,
        )

    return (mk_loader(train, True), mk_loader(val, False), mk_loader(test, False),
            classes, multi_label, pos_weight)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train an urban sound tagging model")
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", default=None, help="override the model preset")
    ap.add_argument("--test-fold", type=int, default=None, help="UrbanSound8K test fold (1-10)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--lr", type=float, default=None, help="override the peak learning rate")
    ap.add_argument("--tag-suffix", default="", help="appended to the run name")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="train for the whole schedule; the checkpoint with the best "
                         "validation score is still the one evaluated")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.model:
        cfg["model"] = args.model
    if args.test_fold is not None:
        cfg["data"]["test_fold"] = args.test_fold
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.no_early_stop:
        # Under the one-cycle schedule an early stop skips the final
        # low-learning-rate phase, so a stopped run is not a converged one.
        cfg["train"]["early_stopping"] = False

    seed = cfg["train"].get("seed", 42)
    set_seed(seed)
    device = get_device(args.device)

    tag = cfg.get("tag") or Path(args.config).stem
    model_tag = cfg["model"] if isinstance(cfg["model"], str) else cfg["model"].get("name", "model")
    run_name = "%s_%s%s_seed%d" % (tag, model_tag, args.tag_suffix, seed)
    if cfg["data"].get("test_fold"):
        run_name += "_fold%d" % cfg["data"]["test_fold"]
    outdir = Path(args.out or cfg.get("out_dir", "results")) / run_name
    outdir.mkdir(parents=True, exist_ok=True)
    log = setup_logging(outdir, name=run_name)

    feat = FeatureConfig(**cfg.get("features", {}))
    train_loader, val_loader, test_loader, classes, multi_label, pos_weight = build_loaders(cfg, feat)
    log.info("device=%s  classes=%d  multi_label=%s" % (device, len(classes), multi_label))
    log.info("train=%d  val=%d  test=%d" % (len(train_loader.dataset), len(val_loader.dataset),
                                            len(test_loader.dataset)))

    model = build_model(cfg["model"], feat=feat, n_classes=len(classes)).to(device)
    n_params = count_parameters(model)
    log.info("model=%s  trainable params=%.2f M" % (cfg["model"], n_params / 1e6))

    criterion = build_criterion(
        multi_label,
        pos_weight.to(device) if pos_weight is not None else None,
        label_smoothing=cfg["train"].get("label_smoothing", 0.0),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["train"]["lr"],
        weight_decay=cfg["train"].get("weight_decay", 1e-2),
    )
    epochs = cfg["train"]["epochs"]
    total_steps = max(len(train_loader), 1) * epochs
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["train"]["lr"], total_steps=total_steps,
        pct_start=cfg["train"].get("warmup_pct", 0.1),
    )
    use_amp = device.type == "cuda" and cfg["train"].get("amp", True)
    scaler = torch.amp.GradScaler(device.type) if use_amp else None

    headline = "micro_auprc" if multi_label else "macro_f1"
    best_score, best_state, best_epoch = -1.0, None, -1
    patience = cfg["train"].get("patience", 20)
    history = []
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        tr = train_one_epoch(
            model, train_loader, optimizer, criterion, device, multi_label,
            mixup_alpha=cfg["train"].get("mixup_alpha", 0.0), scheduler=scheduler,
            scaler=scaler, epoch=epoch,
        )
        val_metrics = evaluate(model, val_loader, device, classes, multi_label)
        score = selection_metric(val_metrics, multi_label)
        history.append({"epoch": epoch, "train_loss": tr["loss"], "val_score": score,
                        "val_macro_f1": val_metrics["macro_f1"]})
        log.info("epoch %3d/%d  loss=%.4f  val_%s=%.4f"
                 % (epoch, epochs, tr["loss"], headline, score))
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
            save_checkpoint({"model": best_state, "config": cfg, "classes": classes,
                             "epoch": epoch, "val_score": score}, outdir / "best.pt")
        elif cfg["train"].get("early_stopping", True) and epoch - best_epoch >= patience:
            log.info("early stopping at epoch %d (best was %d)" % (epoch, best_epoch))
            break

    train_seconds = time.time() - t0
    if best_state is not None:
        model.load_state_dict(best_state)

    # Per-class thresholds are fitted on validation and then APPLIED to test.
    # Re-fitting them on test would inflate every F1 we report.
    val_metrics = evaluate(model, val_loader, device, classes, multi_label)
    val_thresholds = None
    if multi_label and "tuned_thresholds" in val_metrics:
        val_thresholds = np.array([val_metrics["tuned_thresholds"][c] for c in classes])

    test_out = evaluate(model, test_loader, device, classes, multi_label,
                        fixed_thresholds=val_thresholds, return_predictions=True)
    test_metrics, y_true_test, logits_test = test_out

    subsets = None
    if multi_label:
        subsets = subset_metrics(y_true_test, logits_test, classes,
                                 fixed_thresholds=val_thresholds)
        log.info("co-occurring clips: %s", subsets.get("cooccurring", {}).get("n_clips", 0))
    np.savez_compressed(outdir / "predictions_test.npz",
                        y_true=y_true_test, logits=logits_test)

    cost = profile(model, feat, device="cpu",
                   n_runs=cfg.get("eval", {}).get("latency_runs", 30))
    if not cost["latency_trustworthy"]:
        log.warning("latency measurement unreliable (clock drift x%.1f); "
                    "params and MACs remain valid", cost["clock_drift_ratio"])

    log.info("TEST %s=%.4f  macro_f1=%.4f"
             % (headline, test_metrics[headline], test_metrics["macro_f1"]))
    log.info("COST params=%.2f M  cpu_latency=%.1f +- %.1f ms  RTF=%.4f"
             % (cost["params_m"], cost["latency_ms_mean"], cost["latency_ms_std"],
                cost["real_time_factor"]))

    save_json({
        "run": run_name, "config": cfg, "seed": seed, "classes": classes,
        "multi_label": multi_label, "best_epoch": best_epoch,
        "train_seconds": train_seconds, "history": history,
        "val": val_metrics, "test": test_metrics, "subsets": subsets, "cost": cost,
    }, outdir / "metrics.json")
    log.info("wrote %s" % (outdir / "metrics.json"))


if __name__ == "__main__":
    main()

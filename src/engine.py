"""Training and evaluation loops shared by every arm of the comparison.

The same loop trains the CNN baseline and the hybrid, so a difference in the
reported numbers is a difference between the models and not between two
separately tuned training recipes.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .features import mixup
from .metrics import multi_label_metrics, single_label_metrics
from .utils import AverageMeter


def build_criterion(multi_label: bool, pos_weight: torch.Tensor | None = None,
                    label_smoothing: float = 0.0) -> nn.Module:
    if multi_label:
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def soft_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -(targets * logits.log_softmax(dim=-1)).sum(dim=-1).mean()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    multi_label: bool,
    mixup_alpha: float = 0.0,
    scheduler=None,
    grad_clip: float = 5.0,
    scaler: "torch.amp.GradScaler | None" = None,
    epoch: int = 0,
    log_every: int = 0,
) -> Dict[str, float]:
    model.train()
    loss_meter = AverageMeter()
    n_classes = model.n_classes
    amp = scaler is not None and device.type == "cuda"

    pbar = tqdm(loader, desc=f"train epoch {epoch}", leave=False, dynamic_ncols=True)
    for waveform, target in pbar:
        waveform = waveform.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp):
            spec = model.frontend(waveform)
            if mixup_alpha > 0:
                soft = target.float() if multi_label else _one_hot(target, n_classes)
                spec, soft = mixup(spec, soft, mixup_alpha)
                logits = model.forward_spec(spec)
                loss = (criterion(logits, soft) if multi_label
                        else soft_cross_entropy(logits, soft))
            else:
                logits = model.forward_spec(spec)
                loss = criterion(logits, target.float() if multi_label else target)

        optimizer.zero_grad(set_to_none=True)
        if amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        loss_meter.update(loss.item(), waveform.size(0))
        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}")

    return {"loss": loss_meter.avg}


@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device: torch.device
                        ) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_targets = [], []
    for waveform, target in tqdm(loader, desc="eval", leave=False, dynamic_ncols=True):
        logits = model(waveform.to(device, non_blocking=True))
        all_logits.append(logits.float().cpu().numpy())
        all_targets.append(target.cpu().numpy())
    return np.concatenate(all_targets), np.concatenate(all_logits)


def evaluate(model, loader, device, classes, multi_label: bool, threshold: float = 0.5,
             fixed_thresholds=None, return_predictions: bool = False) -> Dict:
    y_true, logits = collect_predictions(model, loader, device)
    if multi_label:
        metrics = multi_label_metrics(y_true, logits, classes, threshold=threshold,
                                      fixed_thresholds=fixed_thresholds)
    else:
        metrics = single_label_metrics(y_true.astype(int), logits, classes)
    if return_predictions:
        return metrics, y_true, logits
    return metrics


def selection_metric(metrics: Dict, multi_label: bool) -> float:
    """The single number used for early stopping / best-checkpoint selection."""
    return metrics["micro_auprc"] if multi_label else metrics["macro_f1"]


def _one_hot(target: torch.Tensor, n_classes: int) -> torch.Tensor:
    return torch.zeros(target.size(0), n_classes, device=target.device).scatter_(
        1, target.view(-1, 1), 1.0
    )

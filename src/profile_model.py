"""Cost side of the accuracy-vs-cost trade-off: parameters, multiply-accumulates
and wall-clock inference latency.

Latency is measured on CPU with batch size 1 and a single thread, because that is
what a SONYC-class sensor node (a Raspberry Pi) actually runs. The timed region
starts at the raw waveform, so the log-mel transform is included -- reporting only
the network's forward pass would understate the cost of the small models, which
is exactly where the trade-off is decided.
"""
from __future__ import annotations

import statistics
import time
from typing import Dict

import torch
import torch.nn as nn

from .features import FeatureConfig
from .utils import count_parameters


def estimate_macs(model: nn.Module, example: torch.Tensor) -> float:
    """MACs per clip. Uses `thop` when installed, otherwise a hook-based count of
    Conv2d / Linear / MultiheadAttention, which covers >95% of the arithmetic in
    both architectures."""
    try:
        from thop import profile as thop_profile  # type: ignore
        macs, _ = thop_profile(model, inputs=(example,), verbose=False)
        return float(macs)
    except Exception:
        return float(_hook_macs(model, example))


def _hook_macs(model: nn.Module, example: torch.Tensor) -> int:
    total = 0
    handles = []

    def conv_hook(module, inp, out):
        nonlocal total
        k = 1
        for size in module.kernel_size:      # 2-D front-end convs and the 1-D
            k *= size                        # convs of the Conformer blocks
        total += out.numel() * (module.in_channels // module.groups) * k

    def linear_hook(module, inp, out):
        nonlocal total
        total += out.numel() * module.in_features

    def mha_hook(module, inp, out):
        # q/k/v/out projections are Linear children already counted by torch when
        # they are exposed; the attention matmuls are added here.
        nonlocal total
        x = inp[0]
        b, t, d = x.shape
        total += 2 * b * t * t * d          # QK^T and (attn @ V)
        total += 4 * b * t * d * d          # in_proj (3d) + out_proj (d)

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Conv1d)):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
        elif isinstance(m, nn.MultiheadAttention):
            handles.append(m.register_forward_hook(mha_hook))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(example)
    if was_training:
        model.train()
    for h in handles:
        h.remove()
    return total


@torch.no_grad()
def measure_latency(
    model: nn.Module,
    example: torch.Tensor,
    n_runs: int = 30,
    n_warmup: int = 5,
    single_thread: bool = True,
) -> Dict[str, float]:
    prev_threads = torch.get_num_threads()
    if single_thread:
        torch.set_num_threads(1)
    model.eval()
    try:
        for _ in range(n_warmup):
            model(example)
        times = []
        for _ in range(n_runs):
            if example.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(example)
            if example.device.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
    finally:
        torch.set_num_threads(prev_threads)

    # Clock-drift guard. On laptops the CPU frequency collapses under sustained
    # single-thread load (we measured an 8x slowdown after ~20 iterations on the
    # development machine), which silently invalidates any latency comparison
    # between models profiled at different points in a sweep. We therefore
    # compare the first and second half of the run and flag the discrepancy
    # instead of reporting a mean that averages two different clock states.
    half = max(len(times) // 2, 1)
    first, second = statistics.fmean(times[:half]), statistics.fmean(times[half:])
    drift = second / max(first, 1e-9)

    ordered = sorted(times)
    return {
        "latency_ms_mean": statistics.fmean(times),
        "latency_ms_std": statistics.stdev(times) if len(times) > 1 else 0.0,
        "latency_ms_median": statistics.median(times),
        "latency_ms_p95": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "latency_ms_first_half": first,
        "latency_ms_second_half": second,
        "clock_drift_ratio": drift,
        "latency_trustworthy": bool(0.8 <= drift <= 1.25),
        "latency_runs": len(times),
        "threads": 1 if single_thread else prev_threads,
    }


def profile(
    model: nn.Module,
    feat: FeatureConfig,
    device: str = "cpu",
    n_runs: int = 30,
    batch_size: int = 1,
) -> Dict[str, float]:
    dev = torch.device(device)
    model_dev = next(model.parameters()).device
    model = model.to(dev)
    n_samples = int(feat.clip_seconds * feat.sample_rate)
    example = torch.randn(batch_size, 1, n_samples, device=dev)

    params = count_parameters(model, trainable_only=False)
    macs = estimate_macs(model, example)
    timing = measure_latency(model, example, n_runs=n_runs)
    model.to(model_dev)

    out = {
        "params": int(params),
        "params_m": params / 1e6,
        "model_size_mb_fp32": params * 4 / 1024 ** 2,
        "macs": macs,
        "gmacs": macs / 1e9,
        "device": device,
        "batch_size": batch_size,
        "clip_seconds": feat.clip_seconds,
    }
    out.update(timing)
    # Real-time factor: <1 means the node keeps up with the microphone.
    out["real_time_factor"] = out["latency_ms_mean"] / (feat.clip_seconds * 1000.0)
    return out


def main() -> None:
    import argparse
    import json

    from .models import PRESETS, build_model

    ap = argparse.ArgumentParser(description="Profile parameters / MACs / latency")
    ap.add_argument("--presets", nargs="*", default=list(PRESETS))
    ap.add_argument("--n-classes", type=int, default=8)
    ap.add_argument("--clip-seconds", type=float, default=10.0)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--out", default="results/cost_profile.json")
    args = ap.parse_args()

    feat = FeatureConfig(clip_seconds=args.clip_seconds)
    rows = {}
    for name in args.presets:
        try:
            model = build_model(name, feat=feat, n_classes=args.n_classes)
        except Exception as exc:
            print("skipping %s: %s" % (name, exc))
            continue
        rows[name] = profile(model, feat, n_runs=args.runs)
        r = rows[name]
        flag = "" if r["latency_trustworthy"] else "  <-- CLOCK DRIFT x%.1f, latency unusable" % r["clock_drift_ratio"]
        print("%-14s params=%7.2f M  GMACs=%6.3f  latency=%7.2f +- %5.2f ms  RTF=%.4f%s"
              % (name, r["params_m"], r["gmacs"], r["latency_ms_mean"],
                 r["latency_ms_std"], r["real_time_factor"], flag))

    if rows and not all(r["latency_trustworthy"] for r in rows.values()):
        print("\nWARNING: this host did not hold a stable clock. Parameter and MAC counts "
              "are hardware-independent and remain valid; the latency column must be "
              "re-measured on the target device (see report/VERIFY.md).")

    from .utils import save_json
    save_json(rows, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

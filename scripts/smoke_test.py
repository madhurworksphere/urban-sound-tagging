"""End-to-end check with no dataset download: shapes, losses, metrics, profiling.

    python scripts/smoke_test.py

Run this before booking GPU time. It is the evidence for the Review-1 claim that
the toolchain is feasible, not a scientific result.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets import SyntheticAudio  # noqa: E402
from src.features import FeatureConfig, LogMelFrontEnd, mixup  # noqa: E402
from src.metrics import multi_label_metrics, single_label_metrics  # noqa: E402
from src.models import PRESETS, build_model  # noqa: E402
from src.profile_model import profile  # noqa: E402
from src.utils import count_parameters, set_seed  # noqa: E402

OK, FAIL = "  ok  ", " FAIL "


def check(name, fn):
    try:
        detail = fn()
    except Exception as exc:  # noqa: BLE001
        print("[%s] %-28s %s: %s" % (FAIL, name, type(exc).__name__, exc))
        return False
    print("[%s] %-28s %s" % (OK, name, detail or ""))
    return True


def main() -> int:
    set_seed(0)
    feat = FeatureConfig(clip_seconds=4.0)
    results = []

    def t_frontend():
        fe = LogMelFrontEnd(feat)
        x = torch.randn(2, 1, int(feat.clip_seconds * feat.sample_rate))
        spec = fe(x)
        assert spec.shape[:3] == (2, 1, feat.n_mels), spec.shape
        assert abs(spec.shape[-1] - feat.n_frames) <= 1, (spec.shape[-1], feat.n_frames)
        return "log-mel %s" % (tuple(spec.shape),)

    def t_dataset():
        ds = SyntheticAudio(n_items=8, n_classes=6, multi_label=True,
                            clip_seconds=feat.clip_seconds, sample_rate=feat.sample_rate)
        wav, y = ds[0]
        assert wav.shape == (1, int(feat.clip_seconds * feat.sample_rate))
        assert y.shape == (6,)
        return "%d items" % len(ds)

    def t_models():
        x = torch.randn(2, 1, int(feat.clip_seconds * feat.sample_rate))
        out = []
        for name in ("cnn_small", "cnn", "hybrid_tiny", "hybrid_small", "hybrid",
                     "hybrid_large", "hybrid_noattn"):
            m = build_model(name, feat=feat, n_classes=8).eval()
            with torch.no_grad():
                logits = m(x)
            assert logits.shape == (2, 8), (name, logits.shape)
            out.append("%s=%.2fM" % (name, count_parameters(m) / 1e6))
        return " ".join(out)

    def t_backward():
        m = build_model("hybrid_tiny", feat=feat, n_classes=6)
        x = torch.randn(4, 1, int(feat.clip_seconds * feat.sample_rate))
        y = torch.rand(4, 6).round()
        spec = m.frontend(x)
        spec, y = mixup(spec, y, alpha=0.3)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m.forward_spec(spec), y)
        loss.backward()
        grads = [p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
        assert grads, "no gradients reached the parameters"
        assert all(torch.isfinite(g).all() for g in grads), "non-finite gradient"
        return "loss=%.4f over %d tensors" % (loss.item(), len(grads))

    def t_attention():
        m = build_model("hybrid_tiny", feat=feat, n_classes=6).eval()
        with torch.no_grad():
            m(torch.randn(1, 1, int(feat.clip_seconds * feat.sample_rate)))
        a = m.last_attention
        assert a is not None and abs(float(a.sum()) - 1.0) < 1e-4, "pooling weights must sum to 1"
        return "%d time tokens" % a.shape[-1]

    def t_metrics():
        import numpy as np
        y = np.random.randint(0, 4, size=40)
        lg = np.random.randn(40, 4)
        s = single_label_metrics(y, lg, [f"c{i}" for i in range(4)])
        assert 0 <= s["macro_f1"] <= 1 and len(s["confusion_matrix"]) == 4
        ym = (np.random.rand(40, 4) > 0.6).astype(float)
        ym[:, 0] = 1
        mm = multi_label_metrics(ym, lg, [f"c{i}" for i in range(4)])
        assert 0 <= mm["micro_auprc"] <= 1
        return "macro_f1=%.3f micro_auprc=%.3f" % (s["macro_f1"], mm["micro_auprc"])

    def t_thresholds_and_subsets():
        """Thresholds fitted on validation must be applied, not re-fitted, on test;
        and the co-occurrence split must partition the clips exactly."""
        import numpy as np

        from src.analysis import cooccurrence_split, subset_metrics

        rng = np.random.default_rng(0)
        classes = [f"c{i}" for i in range(4)]
        y = (rng.random((300, 4)) > 0.6).astype(float)
        lg = rng.normal(size=(300, 4)) + 2.0 * y      # informative logits

        val = multi_label_metrics(y[:150], lg[:150], classes)
        assert "tuned_thresholds" in val, "validation call must fit thresholds"
        thr = np.array([val["tuned_thresholds"][c] for c in classes])

        test = multi_label_metrics(y[150:], lg[150:], classes, fixed_thresholds=thr)
        assert test["thresholds_fitted_on"] == "validation"
        assert np.allclose([test["tuned_thresholds"][c] for c in classes], thr), \
            "test thresholds were re-fitted instead of applied"

        masks = cooccurrence_split(y)
        parts = masks["silent"].sum() + masks["single_tag"].sum() + masks["cooccurring"].sum()
        assert parts == len(y), "co-occurrence split must partition the clips"
        sub = subset_metrics(y[150:], lg[150:], classes, fixed_thresholds=thr)
        assert "cooccurring" in sub
        return "val thr applied to test; subsets %s" % {
            k: v.get("n_clips") for k, v in sub.items()}

    def t_amp_finite():
        """Regression guard: the log-mel front-end must stay in fp32 under
        autocast. In fp16 the squared STFT magnitudes overflow (max 65504),
        AmplitudeToDB turns the inf into NaN, and every downstream metric
        silently becomes NaN. Runs on CUDA when present, else exercises the
        CPU bf16 autocast path."""
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        m = build_model("hybrid_tiny", feat=feat, n_classes=6).to(dev).eval()
        # Deliberately loud input: quiet noise would not overflow and the bug
        # would not reproduce.
        x = (torch.randn(4, 1, int(feat.clip_seconds * feat.sample_rate)) * 20).to(dev)
        with torch.no_grad(), torch.autocast(device_type=dev):
            spec = m.frontend(x)
            assert spec.dtype == torch.float32, "front-end must produce fp32, got %s" % spec.dtype
            assert torch.isfinite(spec).all(), "non-finite log-mel under autocast"
            assert torch.isfinite(m(x)).all(), "non-finite logits under autocast"
        return "%s autocast clean (spec %s)" % (dev, spec.dtype)

    def t_profile():
        m = build_model("hybrid_tiny", feat=feat, n_classes=8)
        c = profile(m, feat, device="cpu", n_runs=3)
        assert c["latency_ms_mean"] > 0 and c["macs"] > 0
        return "%.2fM params, %.2f GMACs, %.0f ms, RTF=%.3f" % (
            c["params_m"], c["gmacs"], c["latency_ms_mean"], c["real_time_factor"])

    for name, fn in [
        ("log-mel front-end", t_frontend),
        ("dataset interface", t_dataset),
        ("model forward passes", t_models),
        ("loss + backward + mixup", t_backward),
        ("attention pooling", t_attention),
        ("metrics", t_metrics),
        ("threshold discipline", t_thresholds_and_subsets),
        ("fp32 front-end under AMP", t_amp_finite),
        ("cost profiling", t_profile),
    ]:
        results.append(check(name, fn))

    n_ok = sum(results)
    print("\n%d/%d checks passed  (presets available: %s)" % (n_ok, len(results), ", ".join(PRESETS)))
    return 0 if n_ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

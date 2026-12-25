from __future__ import annotations

from typing import Any, Dict

from ..features import FeatureConfig
from .cnn_baseline import CNNBaseline
from .cnn_transformer import CNNTransformer

_REGISTRY = {
    "cnn": CNNBaseline,
    "cnn_transformer": CNNTransformer,
}

# Model sizes used for the accuracy-vs-cost sweep in the report.
PRESETS: Dict[str, Dict[str, Any]] = {
    "cnn_small":  {"name": "cnn", "channels": [32, 64, 128]},
    "cnn":        {"name": "cnn", "channels": [64, 128, 256, 512]},
    "hybrid_tiny": {"name": "cnn_transformer", "cnn_channels": [32, 64, 96],
                    "d_model": 96, "n_heads": 3, "n_layers": 2, "dim_feedforward": 192},
    "hybrid_small": {"name": "cnn_transformer", "cnn_channels": [32, 64, 128],
                     "d_model": 128, "n_heads": 4, "n_layers": 3, "dim_feedforward": 256},
    "hybrid":     {"name": "cnn_transformer", "cnn_channels": [64, 128, 256],
                   "d_model": 256, "n_heads": 4, "n_layers": 4, "dim_feedforward": 512},
    "hybrid_large": {"name": "cnn_transformer", "cnn_channels": [64, 128, 256],
                     "d_model": 384, "n_heads": 6, "n_layers": 6, "dim_feedforward": 768},
    # Ablation: the default hybrid with the self-attention encoder removed.
    # NOTE: this removes attention AND the encoder's feed-forward depth, so the
    # two are confounded. Use hybrid_ffn below to separate them.
    "hybrid_noattn": {"name": "cnn_transformer", "cnn_channels": [64, 128, 256],
                      "d_model": 256, "n_heads": 4, "n_layers": 0, "dim_feedforward": 512},
    # Depth-matched control: encoder layers kept, self-attention replaced by an
    # identity token-mixing step, dim_feedforward widened 512 -> 1024 so the
    # parameter count matches `hybrid`. Any difference from `hybrid` is then
    # attributable to self-attention and not to capacity.
    "hybrid_ffn": {"name": "cnn_transformer", "cnn_channels": [64, 128, 256],
                   "d_model": 256, "n_heads": 4, "n_layers": 4,
                   "dim_feedforward": 1024, "attn_mode": "ffn"},
    # Narrow depth-matched control: hybrid_ffn at the hybrid's own feed-forward
    # width (512), so it has fewer parameters than the hybrid. hybrid_ffn gives
    # the attention's parameter budget to wider feed-forward layers; this arm
    # gives it to nothing. Together they bracket the effect of self-attention.
    "hybrid_ffn512": {"name": "cnn_transformer", "cnn_channels": [64, 128, 256],
                      "d_model": 256, "n_heads": 4, "n_layers": 4,
                      "dim_feedforward": 512, "attn_mode": "ffn"},
    # Second hybrid design: the same CNN front-end, width, heads, positions,
    # pooling and head as `hybrid`, with the encoder layers replaced by
    # Conformer blocks (macaron half-step feed-forwards of width 256, a
    # depthwise convolution over 15 tokens, about 1.4 s, between attention and
    # the second feed-forward). Three blocks match the hybrid's parameter count
    # to within 3% (3.47 M against 3.39 M); four would add 0.8 M.
    "hybrid_conformer": {"name": "cnn_transformer", "cnn_channels": [64, 128, 256],
                         "d_model": 256, "n_heads": 4, "n_layers": 3,
                         "dim_feedforward": 256, "attn_mode": "conformer",
                         "conv_kernel": 15},
    "ast":        {"name": "ast"},
    # Linear probe on the frozen AudioSet backbone. Full fine-tuning of the
    # 86 M-parameter model did not fit this machine: epoch times degraded from
    # 12 to 45+ minutes and the run stalled. With the backbone frozen no graph
    # is built through it, so activations and optimiser state for 86 M weights
    # both disappear and all five folds become affordable. It measures the
    # quality of the pretrained representation rather than full adaptation,
    # which is the weaker claim but one we can actually complete.
    "ast_frozen": {"name": "ast", "freeze_backbone": True},
    # The same two AST arms fed the backbone's own 16 kHz fbank input, and the
    # pretrained-CNN probe that pairs with them (features.sample_rate: 16000).
    "ast_native": {"name": "ast", "native_frontend": True},
    "ast_frozen_native": {"name": "ast", "freeze_backbone": True, "native_frontend": True},
    "cnn14_frozen": {"name": "cnn14", "freeze_backbone": True,
                     "checkpoint": "data/pretrained/Cnn14_16k_mAP=0.438.pth"},
}


def build_model(spec: str | Dict[str, Any], feat: FeatureConfig, n_classes: int):
    """`spec` is either a preset name or a dict with a `name` key plus kwargs."""
    if isinstance(spec, str):
        if spec not in PRESETS:
            raise ValueError(f"unknown preset '{spec}'. Available: {sorted(PRESETS)}")
        spec = dict(PRESETS[spec])
    else:
        spec = dict(spec)
        preset = spec.pop("preset", None)
        if preset:
            base = dict(PRESETS[preset])
            base.update(spec)
            spec = base

    name = spec.pop("name")
    if name == "cnn14":
        from .cnn14_probe import CNN14Probe
        return CNN14Probe(feat=feat, n_classes=n_classes, **spec)
    if name == "ast":
        from .ast_transfer import ASTTransfer
        return ASTTransfer(feat=feat, n_classes=n_classes, **spec)
    if name not in _REGISTRY:
        raise ValueError(f"unknown model '{name}'. Available: {sorted(_REGISTRY) + ['ast']}")
    for key in ("cnn_channels", "channels"):
        if key in spec and spec[key] is not None:
            spec[key] = tuple(spec[key])
    return _REGISTRY[name](feat=feat, n_classes=n_classes, **spec)

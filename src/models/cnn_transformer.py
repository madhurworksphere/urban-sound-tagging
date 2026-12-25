"""CNN-Transformer hybrid.

Rationale for the design, in one line: convolutions are the right inductive bias
for the *local* time-frequency texture that distinguishes a jackhammer from a
drill, and self-attention is the right one for the *long-range* temporal
structure that distinguishes a siren sweep from a car horn or separates two
overlapping sources. The CNN also does the sequence-length reduction that makes
the O(T^2) attention affordable on an edge node: 431 mel frames become ~54
tokens before a single attention matrix is formed.

Layout
    log-mel (1 x 128 x T)
      -> 3 conv blocks, pooling (2,2) (2,2) (2,2)     -> (C x 16 x T/8)
      -> frequency collapse (mean + max, then 1x1)    -> (T/8) tokens of size C
      -> linear projection to d_model + positional emb
      -> N transformer encoder layers (pre-norm)
      -> attention pooling over time
      -> linear classifier (softmax for US8K, sigmoid for SONYC)

The second hybrid design (attn_mode="conformer") keeps everything above except
the encoder layers, which become Conformer blocks: convolution is then
interleaved with self-attention inside the encoder instead of acting only
before it.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..features import FeatureConfig
from .base import AudioClassifier, ConvBlock


class AttentionPool(nn.Module):
    """Single learnable query attending over the time tokens.

    Preferred over mean pooling because a 10 s SONYC clip is mostly background:
    the pooled embedding should be dominated by the frames where the event is.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * dim ** -0.5)
        self.scale = dim ** -0.5

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None):
        # x: (B, T, D)
        attn = (x @ self.query) * self.scale                 # (B, T)
        if mask is not None:
            attn = attn.masked_fill(mask, float("-inf"))
        w = attn.softmax(dim=-1)
        return (x * w.unsqueeze(-1)).sum(dim=1), w


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal encoding -- generalises to clip lengths unseen in training
    (US8K clips are 4 s, SONYC clips are 10 s) without re-learning a table."""

    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class FFNOnlyLayer(nn.Module):
    """A pre-norm encoder layer with self-attention removed.

    This is the depth-matched control. The plain ablation (n_layers=0) deletes
    the encoder entirely, which removes self-attention *and* the feed-forward
    sub-layers it is stacked with -- so attention and depth are confounded and
    neither can be credited for a difference. This layer keeps the
    feed-forward path, the residual connections and both LayerNorms, and
    deletes only the attention operation. Widening dim_feedforward to roughly
    4*d_model makes the parameter count match a full encoder layer, so the
    comparison isolates attention rather than capacity.
    """

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm residual around the (now identity) token-mixing step, so the
        # computational graph matches the full layer everywhere except mixing.
        x = x + self.dropout(self.norm1(x))
        h = self.linear2(self.dropout(self.act(self.linear1(self.norm2(x)))))
        return x + self.dropout(h)


class _ConformerFeedForward(nn.Module):
    """LayerNorm -> Linear -> SiLU -> Dropout -> Linear -> Dropout."""

    def __init__(self, d_model: int, hidden: int, dropout: float):
        super().__init__()
        self.sequential = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.sequential(x)


class _ConformerConvolution(nn.Module):
    """LayerNorm -> pointwise conv (2C) -> GLU -> depthwise conv -> BatchNorm
    -> SiLU -> pointwise conv -> Dropout, applied along the token axis."""

    def __init__(self, d_model: int, kernel_size: int, dropout: float):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("conv_kernel must be odd to keep the token count, got %d"
                             % kernel_size)
        self.layer_norm = nn.LayerNorm(d_model)
        self.sequential = nn.Sequential(
            nn.Conv1d(d_model, 2 * d_model, 1),
            nn.GLU(dim=1),
            nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2,
                      groups=d_model),
            nn.BatchNorm1d(d_model),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, 1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D); the convolutions run over T with D as channels.
        return self.sequential(self.layer_norm(x).transpose(1, 2)).transpose(1, 2)


class ConformerLayer(nn.Module):
    """A Conformer block (Gulati et al., 2020), the second hybrid design.

    Macaron layout: half-step feed-forward, multi-head self-attention, the
    convolution module, a second half-step feed-forward, then LayerNorm, each
    sub-module pre-norm and residual. Sub-module names and arithmetic follow
    torchaudio's ConformerLayer (the unit test loads its weights into this
    class and compares outputs); this version is batch-first. Two choices keep
    the comparison with the default hybrid narrow: token positions come from the
    same absolute sinusoidal encoding rather than relative positional encoding,
    and the attention, width and front-end are unchanged, so the arrangement of
    convolution and attention is what differs.
    """

    def __init__(self, d_model: int, n_heads: int, dim_feedforward: int,
                 kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.ffn1 = _ConformerFeedForward(d_model, dim_feedforward, dropout)
        self.self_attn_layer_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                               batch_first=True)
        self.self_attn_dropout = nn.Dropout(dropout)
        self.conv_module = _ConformerConvolution(d_model, kernel_size, dropout)
        self.ffn2 = _ConformerFeedForward(d_model, dim_feedforward, dropout)
        self.final_layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        h = self.self_attn_layer_norm(x)
        h, _ = self.self_attn(h, h, h, need_weights=False)
        x = x + self.self_attn_dropout(h)
        x = x + self.conv_module(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_layer_norm(x)


class CNNTransformer(AudioClassifier):
    def __init__(
        self,
        feat: FeatureConfig,
        n_classes: int,
        cnn_channels: tuple[int, ...] = (64, 128, 256),
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        cnn_dropout: float = 0.1,
        spec_augment: bool = True,
        attn_mode: str = "full",
        conv_kernel: int = 15,
    ):
        super().__init__(feat, n_classes, spec_augment)
        blocks, in_ch = [], 1
        for ch in cnn_channels:
            blocks.append(ConvBlock(in_ch, ch, pool=(2, 2), dropout=cnn_dropout))
            in_ch = ch
        self.blocks = nn.Sequential(*blocks)
        self.time_reduction = 2 ** len(cnn_channels)

        self.proj = nn.Linear(in_ch * 2, d_model)   # mean+max over frequency
        self.pos = PositionalEncoding(d_model)
        self.in_norm = nn.LayerNorm(d_model)
        # n_layers=0 gives the ablation arm: identical CNN front-end, identical
        # attention pooling and head, but no self-attention. Any difference
        # between this and the full hybrid is attributable to the encoder alone,
        # not to the extra depth or to the pooling operator.
        self.n_layers = n_layers
        self.attn_mode = attn_mode
        if attn_mode not in {"full", "ffn", "conformer"}:
            raise ValueError("attn_mode must be 'full', 'ffn' or 'conformer', got %r"
                             % attn_mode)
        if n_layers > 0 and attn_mode == "ffn":
            self.encoder = nn.Sequential(*[
                FFNOnlyLayer(d_model, dim_feedforward, dropout) for _ in range(n_layers)
            ])
        elif n_layers > 0 and attn_mode == "conformer":
            self.encoder = nn.Sequential(*[
                ConformerLayer(d_model, n_heads, dim_feedforward, conv_kernel, dropout)
                for _ in range(n_layers)
            ])
        elif n_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,      # pre-norm: trains without a warm-up schedule
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        else:
            self.encoder = nn.Identity()
        self.out_norm = nn.LayerNorm(d_model)
        self.pool = AttentionPool(d_model)
        self.embed_dim = d_model
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, n_classes)
        self._last_attention: torch.Tensor | None = None

    def tokens(self, spec: torch.Tensor) -> torch.Tensor:
        x = self.blocks(spec)                                  # (B, C, F', T')
        x = torch.cat([x.mean(dim=2), x.amax(dim=2)], dim=1)   # (B, 2C, T')
        x = x.transpose(1, 2)                                  # (B, T', 2C)
        x = self.in_norm(self.proj(x))
        return self.pos(x)

    def encode(self, spec: torch.Tensor) -> torch.Tensor:
        x = self.encoder(self.tokens(spec))
        x = self.out_norm(x)
        emb, attn = self.pool(x)
        self._last_attention = attn.detach()
        return emb

    def head(self, emb: torch.Tensor) -> torch.Tensor:
        return self.fc(self.dropout(emb))

    @property
    def last_attention(self) -> torch.Tensor | None:
        """Pooling weights of the most recent forward pass -- used to plot which
        frames drove a decision (qualitative analysis in the report)."""
        return self._last_attention

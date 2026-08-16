"""
Section 3.1 (left half of Figure 1): The Encoder.

Each EncoderLayer = self-attention sublayer + feed-forward sublayer,
each wrapped in a residual connection + layer norm.

The full Encoder stacks N=6 identical EncoderLayers, per the paper.
"""

import copy
import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .sublayers import PositionwiseFeedForward, ResidualConnection, LayerNorm


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.residual1 = ResidualConnection(d_model, dropout)
        self.residual2 = ResidualConnection(d_model, dropout)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        # Sublayer 1: self-attention -- every source word looks at every
        # other source word (src_mask only blocks padding tokens, nothing else).
        x = self.residual1(x, lambda x_norm: self.self_attn(x_norm, x_norm, x_norm, src_mask))

        # Sublayer 2: feed-forward -- each word processes independently.
        x = self.residual2(x, self.feed_forward)
        return x


class Encoder(nn.Module):
    """Stack of N identical EncoderLayers, followed by a final LayerNorm."""

    def __init__(self, d_model: int, h: int, d_ff: int, n_layers: int, dropout: float = 0.1):
        super().__init__()
        layer = EncoderLayer(d_model, h, d_ff, dropout)
        # deepcopy so each of the N layers has its OWN independent weights,
        # not N references to the same layer.
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.norm = LayerNorm(d_model)

    def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.norm(x)

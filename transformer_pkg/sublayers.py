"""
Section 3.3: Position-wise Feed-Forward Networks
Section 5.4 / Figure 1: Residual connections + Layer Normalization
("Add & Norm" boxes in the architecture diagram)
"""

import torch
import torch.nn as nn


class PositionwiseFeedForward(nn.Module):
    """
    Section 3.3: FFN(x) = max(0, xW1 + b1)W2 + b2

    Applied to each position (each word) SEPARATELY and IDENTICALLY --
    it's the same two-layer MLP re-used at every position, expanding
    d_model -> d_ff -> d_model. In the paper, d_model=512, d_ff=2048.

    Think of self-attention as the layer where words exchange information
    with each other, and the feed-forward layer as the layer where each
    word "thinks alone" about what it just learned.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model) -> (batch, seq_len, d_ff) -> back to d_model
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class LayerNorm(nn.Module):
    """
    Normalizes across the feature dimension (d_model) for each token
    independently, then applies a learned scale (gamma) and shift (beta).
    Stabilizes training in deep stacks of layers.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class ResidualConnection(nn.Module):
    """
    Implements: LayerNorm(x + Sublayer(x))   (Section 5.4)

    "Sublayer" is either the multi-head attention block or the
    feed-forward block. The residual (x + ...) lets gradients flow
    directly through the addition during backprop, which is what makes
    it possible to stack many layers (6 encoder + 6 decoder in the
    paper) without training becoming unstable.

    Note: this implementation uses the common "pre-norm" variant
    (normalize BEFORE the sublayer) which trains more stably than the
    paper's original "post-norm" ordering, while representing the exact
    same conceptual block from Figure 1.
    """

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.norm = LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))

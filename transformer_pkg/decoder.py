"""
Section 3.1 (right half of Figure 1): The Decoder.

Each DecoderLayer has THREE sublayers (one more than the encoder):
  1. Masked self-attention   -- decoder words look at earlier decoder words only
  2. Encoder-decoder attention -- decoder words look at ALL encoder output
  3. Feed-forward

The full Decoder stacks N=6 identical DecoderLayers.
"""

import copy
import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .sublayers import PositionwiseFeedForward, ResidualConnection, LayerNorm


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h, dropout)
        self.cross_attn = MultiHeadAttention(d_model, h, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        self.residual1 = ResidualConnection(d_model, dropout)
        self.residual2 = ResidualConnection(d_model, dropout)
        self.residual3 = ResidualConnection(d_model, dropout)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        """
        x:              (batch, tgt_len, d_model)  -- decoder's own sequence so far
        encoder_output: (batch, src_len, d_model)  -- final encoder output
        src_mask: blocks attention to source PADDING tokens
        tgt_mask: blocks attention to source padding AND to future target
                  tokens (this is the causal mask discussed earlier)
        """
        # Sublayer 1: masked self-attention. Q, K, V all come from the
        # decoder's own (partial) output sequence -- this is where the
        # "can't see the future" masking happens.
        x = self.residual1(x, lambda x_norm: self.self_attn(x_norm, x_norm, x_norm, tgt_mask))

        # Sublayer 2: encoder-decoder (cross) attention. Query comes from
        # the decoder, Key & Value come from the encoder's output. This is
        # literally the decoder "asking" the source sentence: given what
        # I've generated so far, what part of the input is relevant now?
        x = self.residual2(
            x, lambda x_norm: self.cross_attn(x_norm, encoder_output, encoder_output, src_mask)
        )

        # Sublayer 3: feed-forward.
        x = self.residual3(x, self.feed_forward)
        return x


class Decoder(nn.Module):
    """Stack of N identical DecoderLayers, followed by a final LayerNorm."""

    def __init__(self, d_model: int, h: int, d_ff: int, n_layers: int, dropout: float = 0.1):
        super().__init__()
        layer = DecoderLayer(d_model, h, d_ff, dropout)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(n_layers)])
        self.norm = LayerNorm(d_model)

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, encoder_output, src_mask, tgt_mask)
        return self.norm(x)

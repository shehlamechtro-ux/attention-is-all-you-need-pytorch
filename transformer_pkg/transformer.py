"""
The complete Transformer model (Figure 1, full diagram), assembled from
every piece built so far:

  src tokens -> InputEmbeddings -> PositionalEncoding -> Encoder
  tgt tokens -> InputEmbeddings -> PositionalEncoding -> Decoder (+ encoder output)
  decoder output -> Linear projection to vocab size -> softmax (Section 3.4)

Also includes Xavier weight initialization, which the paper's reference
implementation uses to keep training stable from the start.
"""

import torch
import torch.nn as nn

from .embeddings import InputEmbeddings, PositionalEncoding
from .encoder import Encoder
from .decoder import Decoder


class ProjectionLayer(nn.Module):
    """
    Final Linear + Softmax from Section 3.4: converts decoder output
    vectors (d_model-dim) into a probability distribution over the
    target vocabulary, so we can pick/predict the next word.

    The paper also notes (Section 3.4) that this projection matrix can
    be TIED (shared) with the input embedding matrices -- we expose that
    option via `tie_weights`.
    """

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.proj = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model) -> (batch, seq_len, vocab_size)
        # log_softmax (not softmax) because it pairs with NLLLoss/KLDivLoss
        # in a numerically stable way during training.
        return torch.log_softmax(self.proj(x), dim=-1)


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 512,
        h: int = 8,
        d_ff: int = 2048,
        n_layers: int = 6,
        max_seq_len: int = 5000,
        dropout: float = 0.1,
        tie_weights: bool = True,
    ):
        super().__init__()

        self.src_embed = InputEmbeddings(src_vocab_size, d_model)
        self.tgt_embed = InputEmbeddings(tgt_vocab_size, d_model)
        self.src_pos = PositionalEncoding(d_model, max_seq_len, dropout)
        self.tgt_pos = PositionalEncoding(d_model, max_seq_len, dropout)

        self.encoder = Encoder(d_model, h, d_ff, n_layers, dropout)
        self.decoder = Decoder(d_model, h, d_ff, n_layers, dropout)

        self.projection = ProjectionLayer(d_model, tgt_vocab_size)

        if tie_weights and src_vocab_size == tgt_vocab_size:
            # Section 3.4: "we share the same weight matrix between the
            # two embedding layers and the pre-softmax linear transformation"
            self.tgt_embed.embedding.weight = self.src_embed.embedding.weight
            self.projection.proj.weight = self.src_embed.embedding.weight

        self._init_weights()

    def _init_weights(self):
        # Xavier/Glorot uniform init for every weight matrix with dim > 1,
        # as used in the paper's original implementation.
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        x = self.src_embed(src)
        x = self.src_pos(x)
        return self.encoder(x, src_mask)

    def decode(self, tgt: torch.Tensor, encoder_output: torch.Tensor, src_mask, tgt_mask) -> torch.Tensor:
        x = self.tgt_embed(tgt)
        x = self.tgt_pos(x)
        return self.decoder(x, encoder_output, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        """
        src: (batch, src_len) source token ids
        tgt: (batch, tgt_len) target token ids (shifted right during training)
        returns: (batch, tgt_len, tgt_vocab_size) log-probabilities
        """
        encoder_output = self.encode(src, src_mask)
        decoder_output = self.decode(tgt, encoder_output, src_mask, tgt_mask)
        return self.projection(decoder_output)

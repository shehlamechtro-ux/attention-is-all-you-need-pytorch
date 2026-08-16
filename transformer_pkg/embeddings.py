"""
Section 3.4 (Embeddings) + Section 3.5 (Positional Encoding) of
"Attention Is All You Need" (Vaswani et al., 2017).

Two jobs happen here:
1. Turn token IDs (integers) into dense vectors (embeddings).
2. Inject information about word ORDER, since self-attention on its own
   has no notion of sequence position (it looks at all words at once).
"""

import math
import torch
import torch.nn as nn


class InputEmbeddings(nn.Module):
    """
    Converts token indices -> dense vectors of size d_model.

    The paper scales the embedding weights by sqrt(d_model) (Section 3.4).
    This keeps the scale of the embeddings comparable to the positional
    encodings that get added next, so neither signal drowns out the other.
    """

    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len) of token ids -> (batch, seq_len, d_model)
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """
    Section 3.5. Adds a fixed (non-learned) pattern of sine/cosine waves
    to each position so the model can tell word order apart.

    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    Even dimensions get sine, odd dimensions get cosine, and the
    frequency changes across the dimension index i. Because it's a smooth
    mathematical function (not a learned lookup table), the model can
    generalize to sequence lengths it never saw during training, and the
    relative-position relationships (pos + k) are expressible as a linear
    function of PE(pos) -- which is exactly what a self-attention layer
    can exploit.
    """

    def __init__(self, d_model: int, max_seq_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        # Build the (max_seq_len, d_model) table once, at init time.
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)  # (max_seq_len, 1)

        # div_term implements 1 / 10000^(2i/d_model) using exp/log for
        # numerical stability instead of computing a huge power directly.
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)  # even indices
        pe[:, 1::2] = torch.cos(position * div_term)  # odd indices

        pe = pe.unsqueeze(0)  # (1, max_seq_len, d_model) so it broadcasts over batch
        # register_buffer: saved with the model, moved to GPU with .to(device),
        # but NOT updated by the optimizer (it's fixed, not learned).
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :].requires_grad_(False)
        return self.dropout(x)

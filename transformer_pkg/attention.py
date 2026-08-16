"""
Section 3.2 of the paper: Attention.

3.2.1 -> Scaled Dot-Product Attention (the core formula)
3.2.2 -> Multi-Head Attention (run it h times in parallel, in different
         learned subspaces, then combine)
"""

import math
import torch
import torch.nn as nn


def scaled_dot_product_attention(query, key, value, mask=None, dropout: nn.Dropout = None):
    """
    Implements: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) V   (Eq. 1)

    query, key, value: (batch, h, seq_len, d_k)
    mask: (batch, 1, seq_len, seq_len) or (batch, 1, 1, seq_len), optional.
          Positions with mask == 0 are blocked from being attended to.

    Returns:
        output: (batch, h, seq_len, d_k)  -- the attended values
        attn_weights: (batch, h, seq_len, seq_len) -- for inspection/visualization
    """
    d_k = query.size(-1)

    # QK^T: how much does each query word "match" each key word.
    # (batch, h, seq_len_q, d_k) @ (batch, h, d_k, seq_len_k) -> (batch, h, seq_len_q, seq_len_k)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    # The paper's reason for the sqrt(d_k) scaling (end of Section 3.2.1):
    # for large d_k, the dot products grow large in magnitude, pushing
    # softmax into regions with extremely small gradients. Dividing by
    # sqrt(d_k) counteracts that.

    if mask is not None:
        # Fill blocked positions with a very large negative number so that,
        # after softmax, their probability becomes ~0.
        scores = scores.masked_fill(mask == 0, float("-1e9"))

    attn_weights = torch.softmax(scores, dim=-1)

    if dropout is not None:
        attn_weights = dropout(attn_weights)

    output = torch.matmul(attn_weights, value)  # (batch, h, seq_len_q, d_k)
    return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    Section 3.2.2. Instead of a single attention function with d_model-
    dimensional keys/queries/values, the paper projects Q, K, V into `h`
    different, smaller subspaces (d_k = d_model / h each), runs attention
    in each subspace independently and in parallel, then concatenates the
    results and projects once more.

    "Multi-head attention allows the model to jointly attend to
    information from different representation subspaces at different
    positions." -- Section 3.2.2
    """

    def __init__(self, d_model: int, h: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by h (number of heads)"

        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h  # dimension per head

        # Learned projection matrices W_Q, W_K, W_V, W_O from the paper.
        # Each is a single (d_model -> d_model) linear layer; splitting into
        # heads happens by reshaping afterwards -- mathematically equivalent
        # to h separate smaller matrices, but one big matmul is faster.
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)
        self.w_o = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)
        self.attn_weights = None  # stored after forward() for inspection

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, seq_len, d_model) -> (batch, h, seq_len, d_k)
        batch, seq_len, _ = x.shape
        x = x.view(batch, seq_len, self.h, self.d_k)
        return x.transpose(1, 2)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, h, seq_len, d_k) -> (batch, seq_len, d_model)
        batch, h, seq_len, d_k = x.shape
        x = x.transpose(1, 2).contiguous()
        return x.view(batch, seq_len, h * d_k)

    def forward(self, q_input, k_input, v_input, mask=None):
        """
        q_input, k_input, v_input: (batch, seq_len, d_model)

        Note these three are the SAME tensor for self-attention (encoder
        self-attn, decoder masked self-attn) but DIFFERENT for the
        decoder's encoder-decoder attention: q_input comes from the
        decoder, k_input/v_input come from the encoder's output.
        """
        query = self._split_heads(self.w_q(q_input))
        key = self._split_heads(self.w_k(k_input))
        value = self._split_heads(self.w_v(v_input))

        attn_output, self.attn_weights = scaled_dot_product_attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        combined = self._combine_heads(attn_output)
        return self.w_o(combined)

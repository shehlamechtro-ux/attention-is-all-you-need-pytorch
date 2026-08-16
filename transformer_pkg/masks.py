"""
Two kinds of masking are needed, both mentioned in Section 3.2.3:

1. Padding mask: sentences in a batch have different lengths, so shorter
   ones are padded with a <pad> token. We must stop attention from
   treating <pad> tokens as real content.

2. Look-ahead (causal) mask: used only in the decoder's self-attention,
   to block each position from attending to later positions
   ("...to prevent leftward information flow... we mask out ... all
   values in the input of the softmax which correspond to illegal
   connections" -- Section 3.2.3).
"""

import torch


def make_padding_mask(seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """
    seq: (batch, seq_len) of token ids
    returns: (batch, 1, 1, seq_len) of booleans -- True = attend, False = block
    Broadcastable against attention score tensors of shape
    (batch, h, seq_len_q, seq_len_k).
    """
    return (seq != pad_idx).unsqueeze(1).unsqueeze(2)


def make_causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """
    returns: (1, 1, seq_len, seq_len) lower-triangular boolean matrix.
    Row i (a query position) is allowed to attend to columns 0..i only.
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
    return mask.unsqueeze(0).unsqueeze(0)


def make_decoder_mask(tgt_seq: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """
    Combines the target padding mask AND the causal mask with a logical AND,
    so the decoder's self-attention is blocked from both <pad> tokens
    and future positions at once.
    """
    seq_len = tgt_seq.size(1)
    pad_mask = make_padding_mask(tgt_seq, pad_idx)              # (batch, 1, 1, seq_len)
    causal_mask = make_causal_mask(seq_len, device=tgt_seq.device)  # (1, 1, seq_len, seq_len)
    return pad_mask & causal_mask  # (batch, 1, seq_len, seq_len)

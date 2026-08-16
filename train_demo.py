"""
Sanity-check training run: the "copy task".

The model is given a random sequence of tokens as input, and must learn
to output the SAME sequence. This doesn't need any real dataset, but it
exercises every part of the architecture (embeddings, positional
encoding, both encoder and decoder attention, masking, and the final
projection layer) and gives a fast, clear signal that the implementation
is correct: loss should fall and accuracy should rise toward 100%.
"""

import torch
import torch.nn as nn

from transformer_pkg import Transformer, make_padding_mask, make_decoder_mask

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

VOCAB_SIZE = 20     # tokens 2..19 are "real" symbols
PAD, SOS, EOS = 0, 1, 2 + VOCAB_SIZE - 2  # reserve 0=pad, 1=sos; eos = last id
SEQ_LEN = 10
BATCH_SIZE = 32
STEPS = 1500

model = Transformer(
    src_vocab_size=VOCAB_SIZE + 2,   # + pad/sos slot room
    tgt_vocab_size=VOCAB_SIZE + 2,
    d_model=64,
    h=4,
    d_ff=256,
    n_layers=3,
    max_seq_len=32,
    dropout=0.1,
).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, betas=(0.9, 0.98), eps=1e-9)
criterion = nn.NLLLoss(ignore_index=PAD)


def make_batch():
    # random "sentences" using symbol ids 3..VOCAB_SIZE+1 (leave 0=pad, 1=sos, 2=eos free)
    src = torch.randint(3, VOCAB_SIZE + 2, (BATCH_SIZE, SEQ_LEN))
    # decoder input: <sos> + src[:-1]   (teacher forcing, shifted right)
    tgt_input = torch.cat([torch.full((BATCH_SIZE, 1), SOS), src[:, :-1]], dim=1)
    # decoder target: src itself (what the model should predict at each step)
    tgt_output = src.clone()
    return src.to(device), tgt_input.to(device), tgt_output.to(device)


print(f"Training on device: {device}")
model.train()
for step in range(1, STEPS + 1):
    src, tgt_input, tgt_output = make_batch()

    src_mask = make_padding_mask(src, PAD)
    tgt_mask = make_decoder_mask(tgt_input, PAD)

    logits = model(src, tgt_input, src_mask, tgt_mask)  # (batch, seq_len, vocab)

    loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_output.reshape(-1))

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 150 == 0 or step == 1:
        preds = logits.argmax(dim=-1)
        acc = (preds == tgt_output).float().mean().item()
        print(f"step {step:4d} | loss {loss.item():.4f} | token accuracy {acc*100:5.1f}%")

# Final qualitative check: does it actually copy a fresh example correctly?
model.eval()
with torch.no_grad():
    src, tgt_input, tgt_output = make_batch()
    src_mask = make_padding_mask(src, PAD)
    tgt_mask = make_decoder_mask(tgt_input, PAD)
    logits = model(src, tgt_input, src_mask, tgt_mask)
    preds = logits.argmax(dim=-1)

    print("\nQualitative check (first 3 examples in final batch):")
    for i in range(3):
        print(f"  input:     {src[i].tolist()}")
        print(f"  predicted: {preds[i].tolist()}")
        print(f"  match: {(preds[i] == tgt_output[i]).all().item()}\n")

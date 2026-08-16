# Attention Is All You Need — PyTorch Implementation from Scratch

A complete, from-scratch PyTorch implementation of the Transformer architecture from Vaswani et al. (2017), [*"Attention Is All You Need"*](https://arxiv.org/abs/1706.03762) (arXiv:1706.03762) — built layer by layer with no shortcuts (no `nn.Transformer` built-in), then trained on a real English→German translation task.

This was built as a learning project to understand the architecture behind modern LLMs at the implementation level, not just conceptually.

## What's implemented

Every component maps directly to a section of the paper:

| Component | Paper section | File |
|---|---|---|
| Token embeddings + sinusoidal positional encoding | 3.4, 3.5 | `transformer_pkg/embeddings.py` |
| Scaled dot-product attention + multi-head attention | 3.2.1, 3.2.2 | `transformer_pkg/attention.py` |
| Position-wise feed-forward, layer norm, residual connections | 3.3, 5.4 | `transformer_pkg/sublayers.py` |
| Encoder stack (self-attention + FFN, N=6) | 3.1 | `transformer_pkg/encoder.py` |
| Decoder stack (masked self-attn + cross-attn + FFN, N=6) | 3.1 | `transformer_pkg/decoder.py` |
| Padding mask + causal (look-ahead) mask | 3.2.3 | `transformer_pkg/masks.py` |
| Full model assembly, weight tying, Xavier init | 3.4, Fig. 1 | `transformer_pkg/transformer.py` |

## Repo structure

```
.
├── transformer_pkg/           # Modular architecture implementation
│   ├── embeddings.py          # Input embeddings + positional encoding
│   ├── attention.py           # Scaled dot-product + multi-head attention
│   ├── sublayers.py           # Feed-forward, LayerNorm, residual connections
│   ├── encoder.py             # Encoder layer + stack
│   ├── decoder.py             # Decoder layer + stack
│   ├── masks.py                # Padding + causal masking utilities
│   └── transformer.py         # Full Transformer model
├── notebooks/
│   ├── attention_is_all_you_need.ipynb        # Architecture walkthrough + copy-task proof of correctness
│   └── english_to_german_translation.ipynb    # Real training run on Multi30k EN-DE data
├── train_demo.py               # Standalone script: copy-task sanity check
├── requirements.txt
└── README.md
```

## Results

Trained on [Multi30k](https://github.com/multi30k/dataset) (29,000 English-German sentence pairs, image captions):

| Metric | Value |
|---|---|
| Model config | `d_model=256, heads=8, d_ff=1024, layers=3` |
| Parameters | 7,577,408 |
| Best val loss | 1.5998 |
| **BLEU score** (val subset) | **34.31** |

For reference, the paper's full-scale base model (65M params, 6 layers, trained on WMT14) reports 27.3 BLEU on English→German — this smaller model scores higher because Multi30k's short, repetitive image-caption sentences are a much easier task than WMT's diverse news/parliamentary text.

**Example translation:**
```
EN: The dog is running in the park.
DE: Der Hund läuft im Park.
```

## How to run

### Option 1 — Google Colab (recommended)
Open `notebooks/english_to_german_translation.ipynb` directly in Colab, set Runtime → GPU, and run all cells. It downloads the dataset, trains a BPE tokenizer, trains the model with early stopping/checkpointing, and evaluates BLEU — fully self-contained.

### Option 2 — Local / script
```bash
pip install -r requirements.txt
python train_demo.py   # quick copy-task correctness check, no dataset needed
```

Then import the package directly:
```python
from transformer_pkg import Transformer, make_padding_mask, make_decoder_mask

model = Transformer(
    src_vocab_size=8000, tgt_vocab_size=8000,
    d_model=512, h=8, d_ff=2048, n_layers=6,   # paper's base config
)
```

## What's deliberately out of scope

Training-infrastructure details not central to the architecture itself: byte-pair encoding vocabulary construction beyond the notebook's basic setup, beam search decoding (greedy decoding is used instead), and multi-GPU training.

## Reference

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS 2017*. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

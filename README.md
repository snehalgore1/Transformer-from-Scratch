# Transformer from Scratch — EE 508: Hardware Foundations of ML

A full encoder-decoder Transformer built from scratch in PyTorch for English-to-Spanish translation, including multi-head attention, sinusoidal positional encoding, a custom word tokenizer, and beam search decoding.

## What's Implemented

All core Transformer components are implemented from scratch (no HuggingFace):

| Component | Description |
|-----------|-------------|
| `MultiHeadAttention` | Scaled dot-product attention with multiple heads; Q/K/V projections and output linear |
| `PositionalEncoding` | Sinusoidal encoding added to token embeddings before each encoder/decoder stack |
| `PositionWiseFeedForward` | Two-layer MLP (d_model → d_ff → d_model) with ReLU, applied position-wise |
| `EncoderLayer` | Self-attention + FFN with residual connections and layer norm |
| `DecoderLayer` | Masked self-attention + cross-attention + FFN with residuals and layer norm |
| `Transformer` | Full encoder-decoder stack with source/target masking and shared embedding space |
| `SimpleWordTokenizer` | Word-level tokenizer with SOS/EOS/PAD tokens, `encode` and `decode` methods |
| `pad_sequences` | Variable-length sequence padding for batching |
| `beam_search` | Beam search decoder (configurable beam width) for inference |

## Dataset

20,000 short English-Spanish sentence pairs from the [ManyThings Tatoeba export](https://www.manythings.org/anki/), loaded from flat text files (`data/english.txt`, `data/spanish.txt`). A configurable subset is used for training to keep runtime practical on Colab/CARC.

## Usage

Open `files/Transformer.ipynb` in Google Colab or Jupyter. The notebook is self-contained — it loads data, trains the model, and runs beam search inference.

```bash
# If running locally
jupyter notebook files/Transformer.ipynb
```

GPU strongly recommended (trained on USC CARC with a CUDA-capable GPU and also compatible with Google Colab T4).

## Key Concepts

- **Causal masking** in the decoder prevents attention to future tokens during training.
- **Sinusoidal positional encoding** injects sequence order into the permutation-invariant attention mechanism.
- **Beam search** outperforms greedy decoding for translation quality by maintaining multiple candidate sequences at each step.
- Layer normalization and residual connections stabilize training across deep stacks.

## References

- Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017)
- [ManyThings English-Spanish dataset](https://www.manythings.org/anki/)
- Course: EE 508 — Hardware Foundations of Machine Learning, USC Viterbi (Spring 2026), Instructor: Arash Saifhashemi

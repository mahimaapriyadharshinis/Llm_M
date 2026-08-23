| Run | Description | Vocab | Params | Final Val Loss | Best Val PPL | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `baseline_rope_swiglu_char` | RoPE + SwiGLU/RMSNorm, char tokenizer (matches train.py's default architecture) | 69 | 339,360 | 2.0433 | 7.61 | 108.4 |
| `sinusoidal_instead_of_rope` | Sinusoidal positional embeddings instead of RoPE (everything else identical to baseline) | 69 | 339,360 | 2.8431 | 17.17 | 110.3 |
| `gelu_layernorm_instead_of_swiglu` | GELU FeedForward + LayerNorm instead of SwiGLU + RMSNorm (everything else identical to baseline) | 69 | 341,472 | 2.1517 | 8.37 | 126.0 |
| `word_tokenizer` | Same architecture as baseline, but word-level tokenizer (~13k vocab vs ~69 for char) | 13,336 | 1,612,992 | 4.9541 | 119.68 | 256.2 |
| `bpe_tokenizer` | Same architecture as baseline, but the from-scratch BPE tokenizer (~1k vocab) | 1,000 | 428,736 | 5.0920 | 162.71 | 8361.6 |

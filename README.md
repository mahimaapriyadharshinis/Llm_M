# Decoder-Only Large Language Model (LLM) from Scratch

[![Tests](https://github.com/mahimaapriyadharshinis/Llm_M/actions/workflows/tests.yml/badge.svg)](https://github.com/mahimaapriyadharshinis/Llm_M/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end educational and production-level Generative Pre-trained Transformer (GPT-style) Language Model implemented completely from scratch using **Python** and **PyTorch**. 

This project demonstrates the complete engineering pipeline of modern Large Language Models: tokenization strategies, scaled self-attention, SOTA Transformer layer architectures (LLaMA 3 standards), autoregressive decoding, and a web dashboard interface.

---

## Results at a Glance

**Sample generation** (from `model_checkpoint.pt`, prompt `"ROMEO:\n"`, temperature 0.7 / top-k 40 / top-p 0.9):
```text
ROMEO:
Ay, but I pray, speak.

Nurse:
Why art thou so well; for this is not a
duke to-morrow, and what's in't, I beseech you.

ROMEO:
What news? that's my brother so much to me?

CAPULET:
Farewell, sir; I will give her honour on the
the house: he hath been gone, we have fought with him, if
in your mother were his life be said, 'tis my son
sue the people's love.
```

**The architectural claims below are backed by measured ablations, not just cited from papers** (full methodology in [Section 6](#6-ablation-studies)):

| Ablation | Result |
|---|---|
| RoPE vs. sinusoidal positions | RoPE wins clearly: val loss **2.04** vs **2.84** (perplexity 7.6 vs 17.2) |
| SwiGLU+RMSNorm vs. GELU+LayerNorm | SwiGLU wins: val loss **2.04** vs **2.15** |

![Ablation comparison](experiments/ablation_comparison.png)

Causal masking is also verified visually via per-head attention heatmaps ([Section 6](#attention-visualization)) rather than just asserted:

![Attention heatmap](experiments/attention_heatmap.png)

---

## 1. Executive Summary & Architecture Overview

The core model is a **Decoder-Only Transformer** built without high-level NLP abstractions. It processes input token IDs, injects positional information, passes activations through stacked Transformer blocks, and predicts the next token's probability distribution over the vocabulary.

### Computational Pipeline Diagram

```text
Input Token IDs: [B, T]
      │
      ▼
[ Token Embeddings Lookup ] + [ Positional Encoding (RoPE / Sinusoidal) ]
      │
      ├─────────────────────────────────────────┐
      ▼                                         │ (Residual Skip Connection)
[ RMSNorm / LayerNorm ]                         │
      │                                         │
      ▼                                         │
[ Causal Multi-Head Attention (KV Cache) ]      │
      │                                         │
      ▼                                         │
   ( Add ) <────────────────────────────────────┘
      │
      ├─────────────────────────────────────────┐
      ▼                                         │ (Residual Skip Connection)
[ RMSNorm / LayerNorm ]                         │
      │                                         │
      ▼                                         │
[ Position-wise SwiGLU / GELU FeedForward ]     │
      │                                         │
      ▼                                         │
   ( Add ) <────────────────────────────────────┘
      │
      ▼
 ( Repeated across N Stacked Blocks )
      │
      ▼
[ Final RMSNorm / LayerNorm ]
      │
      ▼
[ Language Model Projection Head ] ──> Output Logits: [B, T, Vocab_Size]
```

---

## 2. Advanced SOTA Architectural Features

This codebase incorporates modern architectural advancements used in state-of-the-art models like **LLaMA 3**, **Mistral**, and **PaLM 2**:

1. **Rotary Position Embeddings (RoPE)** ([src/embeddings.py](file:///c:/Python%20projects/llmmodel/src/embeddings.py)):
   * Rotates Query ($Q$) and Key ($K$) vectors in 2D plane projections using complex exponentiation based on absolute positions.
   * Preserves relative distance properties ($\mathbf{q}_m^T \mathbf{k}_n$ depends purely on relative distance $m-n$), enabling superior context extrapolation.

2. **RMSNorm (Root Mean Square Normalization)** ([src/layers.py](file:///c:/Python%20projects/llmmodel/src/layers.py)):
   * Replaces standard LayerNorm by scaling activation channels without computing the mean:
     $$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d} \sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$
   * Reduces memory bandwidth overhead and accelerates training throughput.

3. **SwiGLU Activation Function** ([src/layers.py](file:///c:/Python%20projects/llmmodel/src/layers.py)):
   * Replaces GELU in FeedForward networks with a Gated Linear Unit using SiLU activations:
     $$\text{SwiGLU}(x) = \Big(\text{SiLU}(x W_{\text{gate}}) \otimes (x W_{\text{up}})\Big) W_{\text{down}}$$
   * Improves representation quality and optimization stability.

4. **KV Caching (Key-Value Cache)** ([src/attention.py](file:///c:/Python%20projects/llmmodel/src/attention.py) & [src/generate.py](file:///c:/Python%20projects/llmmodel/src/generate.py)):
   * Stores previous Key ($K$) and Value ($V$) activations during autoregressive generation.
   * Reduces token generation time complexity from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$ per token.

5. **Repetition Penalty Mechanism** ([src/generate.py](file:///c:/Python%20projects/llmmodel/src/generate.py)):
   * Dynamically penalizes logit scores of tokens generated in recent context history to eliminate phrase loops.

---

## 3. Project Directory Structure

```text
llmmodel/
│
├── README.md                 # Complete technical documentation & internship report
├── requirements.txt          # Core dependencies (PyTorch, Flask, Tiktoken, PyQt5, Matplotlib)
│
├── data/                     # Text dataset directory
│   └── input.txt             # Tiny Shakespeare corpus
│
├── src/                      # Source code implementation
│   ├── config.py             # Hyperparameters (single source of truth), paths & device settings
│   ├── data_loader.py        # Dataset loading & train/val splitters
│   ├── data_loader_batch.py  # Mini-batch random generator with GPU placement
│   ├── tokenizer.py          # Character, Word, and BPE Tokenizer modules
│   ├── embeddings.py         # Token, Sinusoidal & RoPE positional embeddings
│   ├── attention.py          # Scaled Dot-Product & Multi-Head Attention
│   ├── layers.py             # LayerNorm, RMSNorm, GELU, SwiGLU & TransformerBlock
│   ├── model.py               # Main Decoder-Only GPT Model architecture
│   ├── checkpoint.py         # Shared checkpoint/tokenizer loader used by chat.py, gui_app.py, webui/app.py
│   ├── train.py               # Training loop, Cosine LR scheduler & evaluation
│   ├── generate.py           # Decoding strategies (Greedy, Top-K, Top-P, Repetition Penalty)
│   ├── chat.py                # CLI chat interface (requires a trained checkpoint)
│   └── gui_app.py            # PyQt5 desktop GUI
│
├── webui/                    # Interactive web dashboard
│   └── app.py                # Flask Web UI server & interactive playground
│
└── tests/                    # Unit testing suite
    ├── test_tokenizer.py
    ├── test_embeddings.py
    ├── test_attention.py
    ├── test_model.py
    ├── test_generate.py
    └── test_checkpoint.py
```

`model_checkpoint.pt`, `bpe_tokenizer.pkl`, and `metrics_plot.png` are generated by `train.py` and are gitignored -- they'll appear in your working directory after your first training run, but aren't part of the repo.

---

## 4. Getting Started & Execution Commands

### Environment Setup
1. Activate virtual environment:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
2. Install the project (installs dependencies and puts `src` on the path as an editable package, so `python src/train.py`, `python src/chat.py`, etc. work from anywhere without manual `sys.path` hacks):
   ```powershell
   pip install -e .
   ```

### Run Unit Tests
Validate shape correctness, causal masking, layer dimensions, decoding, and checkpoint round-trips across all 24 tests:
```powershell
python -m unittest discover -s tests
```

### Lint
```powershell
pip install -e ".[dev]"
python -m ruff check .
```
Both the test suite and lint run in CI on every push/PR (see the badge above).

### Train the LLM Model
Train the Transformer model (defaults to the from-scratch BPE tokenizer; pass `--tokenizer tiktoken` for the GPT-2 vocab instead):
```powershell
python src/train.py --iters 2000 --eval_interval 200
```
This saves `model_checkpoint.pt` (and `bpe_tokenizer.pkl` if using the `bpe` tokenizer) to the repo root. `chat.py`, `gui_app.py`, and `webui/app.py` all require this checkpoint to exist -- they load it via `src/checkpoint.py` rather than running on untrained weights.

### Chat with the Model (CLI)
```powershell
python src/chat.py
```

### Launch Interactive Web UI
Start the web dashboard at `http://127.0.0.1:5000`:
```powershell
python webui/app.py
```

### Run via Docker
The image bundles the code and dependencies for the Flask web UI (not the PyQt5 desktop GUI, which needs a local display). Trained artifacts aren't baked into the image, so mount them in:
```powershell
docker build -t llmmodel .
docker run -p 5000:5000 -v "${PWD}/model_checkpoint.pt:/app/model_checkpoint.pt" -v "${PWD}/bpe_tokenizer.pkl:/app/bpe_tokenizer.pkl" llmmodel
```

---

## 5. Technical Interview Questions & Answers

**Q1: Why do we divide by $\sqrt{d_k}$ in Scaled Dot-Product Attention?**
* **Answer**: As vector dimension $d_k$ grows, dot product magnitudes scale up. Large dot products push Softmax activations into flat regions with tiny gradients (vanishing gradients). Dividing by $\sqrt{d_k}$ scales variance back to 1, maintaining gradient flow.

**Q2: What is the difference between Pre-LN and Post-LN?**
* **Answer**: Post-LN applies normalization *after* residual addition ($x + \text{Sublayer}(x)$), causing unstable gradient propagation in deep networks. Pre-LN applies normalization *before* entering sublayers ($x + \text{Sublayer}(\text{LN}(x))$), allowing uninhibited gradient flow down residual paths.

**Q3: How does Rotary Position Embedding (RoPE) extrapolate context?**
* **Answer**: RoPE rotates Query ($Q$) and Key ($K$) vectors in 2D plane pairs using complex numbers based on position indexes. Because inner products $\mathbf{q}_m^T \mathbf{k}_n$ depend strictly on relative distance $m-n$, the model generalizes to sequence lengths beyond its training window.

**Q4: How does KV Caching reduce computational complexity?**
* **Answer**: Standard generation recomputes Key/Value states for all preceding $N-1$ tokens at every new step ($\mathcal{O}(N^2)$). KV Caching stores previous $K$ and $V$ activations in memory, requiring compute for only the newly appended token ($\mathcal{O}(N)$).

---

## 6. Ablation Studies

The claims in Section 2 (RoPE, SwiGLU/RMSNorm are architectural improvements) are backed by actual runs on this dataset, not just cited from papers. `experiments/run_ablations.py` trains 5 otherwise-identical small models (embed_dim=96, 4 heads, 3 blocks, block_size=64, 1200 iterations each -- deliberately scaled down from the full training config so all runs finish in minutes on CPU) and isolates one architectural choice per run:

| Run | Description | Vocab | Params | Final Val Loss | Best Val PPL | Time (s) |
|---|---|---:|---:|---:|---:|---:|
| `baseline_rope_swiglu_char` | RoPE + SwiGLU/RMSNorm, char tokenizer (matches train.py's default architecture) | 69 | 339,360 | 2.0433 | 7.61 | 108.4 |
| `sinusoidal_instead_of_rope` | Sinusoidal positional embeddings instead of RoPE (everything else identical to baseline) | 69 | 339,360 | 2.8431 | 17.17 | 110.3 |
| `gelu_layernorm_instead_of_swiglu` | GELU FeedForward + LayerNorm instead of SwiGLU + RMSNorm (everything else identical to baseline) | 69 | 341,472 | 2.1517 | 8.37 | 126.0 |
| `word_tokenizer` | Same architecture as baseline, but word-level tokenizer (~13k vocab vs ~69 for char) | 13,336 | 1,612,992 | 4.9541 | 119.68 | 256.2 |
| `bpe_tokenizer` | Same architecture as baseline, but the from-scratch BPE tokenizer (~1k vocab) | 1,000 | 428,736 | 5.0920 | 162.71 | 8,361.6 |

![Ablation comparison](experiments/ablation_comparison.png)

**Findings:**
- **RoPE vs sinusoidal positions**: RoPE reaches val loss 2.04 vs sinusoidal's 2.84 (perplexity 7.6 vs 17.2) at the same iteration count -- a large, consistent gap in favor of RoPE on this task, not just a theoretical claim.
- **SwiGLU+RMSNorm vs GELU+LayerNorm**: SwiGLU/RMSNorm reaches 2.04 vs 2.15 -- a smaller but consistent improvement, matching what the LLaMA/Mistral papers report directionally.
- **Tokenizer comparison caveat**: the word/BPE runs show *much* higher loss than char, but this is not an apples-to-apples comparison -- cross-entropy loss depends on the number of output classes (69 for char vs 1,000-13,336 for BPE/word), so a word-level model starts from a much harder classification problem and needs far more iterations/data to catch up. These runs demonstrate *that* effect concretely rather than showing one tokenizer is unconditionally better.
- **Unplanned finding**: the from-scratch `SimpleBPETokenizer` (`src/tokenizer.py`) took **~2.3 hours** just to *train* the tokenizer itself (before any model training), while every other run finished in under 5 minutes total. Its merge-learning loop rescans the entire corpus on every single merge (O(num_merges × corpus_size)), which doesn't scale -- a real, measured limitation of the from-scratch implementation, not a hypothetical one. Production BPE implementations (e.g. `tiktoken`, HuggingFace `tokenizers`) avoid this with incremental pair-frequency tracking.

Raw per-run metrics: `experiments/results.json`. To reproduce: `python experiments/run_ablations.py`.

### Attention Visualization
`experiments/visualize_attention.py` loads the trained checkpoint, runs a sample prompt through it, and plots per-layer/per-head attention weight heatmaps via forward hooks (without modifying the model's return signature). Useful for sanity-checking that causal masking is actually causal (strictly lower-triangular) and for seeing *what* individual heads attend to -- e.g. some heads act as "attention sinks" fixating on the first token, others track local context along the diagonal:
```powershell
python experiments/visualize_attention.py "ROMEO:\nWhat light through yonder window breaks?"
```

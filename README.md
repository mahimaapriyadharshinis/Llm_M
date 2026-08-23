# Decoder-Only Large Language Model (LLM) from Scratch

[![Tests](https://github.com/mahimaapriyadharshinis/Llm_M/actions/workflows/tests.yml/badge.svg)](https://github.com/mahimaapriyadharshinis/Llm_M/actions/workflows/tests.yml)

An end-to-end educational and production-level Generative Pre-trained Transformer (GPT-style) Language Model implemented completely from scratch using **Python** and **PyTorch**. 

This project demonstrates the complete engineering pipeline of modern Large Language Models: tokenization strategies, scaled self-attention, SOTA Transformer layer architectures (LLaMA 3 standards), autoregressive decoding, and a web dashboard interface.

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
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

### Run Unit Tests
Validate shape correctness, causal masking, layer dimensions, decoding, and checkpoint round-trips across all 24 tests:
```powershell
python -m unittest discover -s tests
```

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

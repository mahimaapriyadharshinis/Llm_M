# Large Language Model (LLM) from Scratch in PyTorch

An educational project that implements a Decoder-Only Generative Pre-trained Transformer (GPT-style) language model completely from scratch using Python and PyTorch. This repository contains the complete implementation, explanations, derivations, and documentation.

## Project Structure

```text
llmmodel/
│
├── .gitignore
├── requirements.txt
├── README.md              # Project report & architectural guide
│
├── data/                  # Text datasets
│   └── input.txt          # Tiny Shakespeare dataset
│
├── src/                   # Core implementation
│   ├── config.py          # Model configurations & hyperparameter definitions
│   ├── data_loader.py     # Dataset downloader and train/val splitter
│   ├── data_loader_batch.py # Random mini-batch generator
│   ├── tokenizer.py       # Custom tokenizers (Char, Word, BPE) from scratch
│   ├── embeddings.py      # Token & Sinusoidal positional embeddings
│   ├── attention.py       # Scaled Dot-Product, Causal, and Multi-Head Attention
│   ├── layers.py          # LayerNorm, FeedForward, and TransformerBlock
│   ├── model.py           # Stacked Decoder GPT Model Architecture
│   ├── train.py           # Training loop and metric plotting
│   └── generate.py        # Text generation decoding strategies
│
└── tests/                 # Architectural shape and logic unit tests
    ├── test_tokenizer.py
    ├── test_embeddings.py
    ├── test_attention.py
    └── test_model.py
```

---

## Architecture Diagram

Below is the computational pipeline of our decoder-only LLM:

```text
Input Token IDs: [B, T]
      │
      ▼
[ Token Embeddings Lookup ] + [ Sinusoidal Positional Embeddings ]
      │
      ├───────────────────────────────┐
      ▼                               │ (Residual Connection)
[ Layer Normalization ]               │
      │                               │
      ▼                               │
[ Multi-Head Causal Attention ]       │
      │                               │
      ▼                               │
   ( Add ) <──────────────────────────┘
      │
      ├───────────────────────────────┐
      ▼                               │ (Residual Connection)
[ Layer Normalization ]               │
      │                               │
      ▼                               │
[ Position-wise FeedForward (GELU) ]  │
      │                               │
      ▼                               │
   ( Add ) <──────────────────────────┘
      │
      ▼
 ( Repeated for N stacked blocks )
      │
      ▼
[ Final Layer Normalization ]
      │
      ▼
[ Language Model Projection Head ] -> Outputs Logits: [B, T, Vocab_Size]
```

---

## Mathematical Formulations

### 1. Positional Embeddings (Sinusoidal)
To encode token sequence indexes, we inject stationary geometric coordinate vectors:
$$PE(pos, 2i) = \sin\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)$$
$$PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{\frac{2i}{d_{model}}}}\right)$$

### 2. Multi-Head Self-Attention
For inputs projected into Query ($Q$), Key ($K$), and Value ($V$) representations, attention maps context relevance:
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M\right) V$$
Where $M$ is the causal attention mask:
$$M_{ij} = \begin{cases} 0 & \text{if } i \ge j \\ -\infty & \text{if } i < j \end{cases}$$

### 3. Layer Normalization
Standardizes activation vectors across hidden dimension channels:
$$\text{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$

---

## Technical Implementations

### Custom BPE Tokenizer
Located in [tokenizer.py](file:///c:/Python%20projects/llmmodel/src/tokenizer.py), BPE starts with character-level splits and iteratively merges the most frequent pairs of vocabulary subunits to build optimal subwords.

### Causal Masking
Located in [attention.py](file:///c:/Python%20projects/llmmodel/src/attention.py), causal masking sets upper-triangular dot-product scores to $-\infty$ prior to Softmax, preventing future tokens from leaking information backwards.

### Decoding Strategies
Located in [generate.py](file:///c:/Python%20projects/llmmodel/src/generate.py), we implemented:
*   **Greedy Decoding**: Pick the highest-probability token.
*   **Temperature Sampling**: Scaling logits dynamically ($logits / T$) to control randomness.
*   **Top-K and Top-P (Nucleus) Filtering**: Truncating the long tail of low-probability options.

---

## Getting Started

### 1. Install Dependencies
Ensure you have activated your environment:
```powershell
pip install -r requirements.txt
```

### 2. Run Unit Tests
Validate shape correctness and causal masking properties:
```powershell
$env:PYTHONPATH="."
python -m unittest discover -s tests
```

### 3. Train Model
Train a mini-GPT model on Tiny Shakespeare and generate sample text:
```powershell
python src/train.py
```

---

### Modern SOTA Upgrades (Placement Features)
* **Rotary Position Embeddings (RoPE)**: Implemented in [embeddings.py](file:///c:/Python%20projects/llmmodel/src/embeddings.py), RoPE encodes relative positions using complex multiplication / 2D rotations, enabling superior context extrapolation as seen in LLaMA 3.
* **RMSNorm (Root Mean Square Normalization)**: Implemented in [layers.py](file:///c:/Python%20projects/llmmodel/src/layers.py), RMSNorm replaces standard LayerNorm for faster activation scaling without mean computation.
* **SwiGLU Activation**: Implemented in [layers.py](file:///c:/Python%20projects/llmmodel/src/layers.py), SwiGLU provides gated non-linear transformations for better representations.
* **KV Caching**: Implemented in [attention.py](file:///c:/Python%20projects/llmmodel/src/attention.py) and [generate.py](file:///c:/Python%20projects/llmmodel/src/generate.py), caching previous Key and Value states speeds up autoregressive inference from $\mathcal{O}(N^2)$ to $\mathcal{O}(N)$ per token.

---

## Placement Questions & Answers

**Q1: Why do we divide by $\sqrt{d_k}$ in Scaled Dot-Product Attention?**
* *Answer*: As the embedding size $d_k$ increases, the magnitude of the dot products grows. Large dot products push the softmax function into regions with extremely small gradients (vanishing gradients). Dividing by $\sqrt{d_k}$ scales variance back to 1, stabilizing training.

**Q2: What is the difference between Pre-LN and Post-LN?**
* *Answer*: Post-LN applies LayerNorm *after* the residual addition ($x + \text{Sublayer}(x)$), which can lead to unstable gradient propagation in very deep networks. Pre-LN (used in GPT-2/3 and our implementation) applies LayerNorm *before* entering the sublayer ($x + \text{Sublayer}(\text{LN}(x))$), allowing gradients to flow unimpeded through the residual connection.

**Q3: How does Byte Pair Encoding (BPE) handle Out-Of-Vocabulary (OOV) tokens?**
* *Answer*: Since BPE builds its vocabulary starting from single characters, any unseen word can be split down to its component characters (or base subwords), preventing OOV failures.

**Q4: Why prefer Rotary Position Embeddings (RoPE) over Sinusoidal Positional Embeddings?**
* *Answer*: Sinusoidal embeddings add static position vectors directly to token embeddings. RoPE rotates Query and Key representations in complex vector space based on token positions. This naturally preserves relative distance properties ($\mathbf{q}_m^T \mathbf{k}_n$ depends only on $m - n$), allowing the model to extrapolate beyond the context lengths trained on.

**Q5: How does KV Caching reduce computational complexity during generation?**
* *Answer*: In standard autoregressive generation, generating the $N$-th token requires recomputing Attention keys and values for all $N-1$ previous tokens ($\mathcal{O}(N^2)$). KV Caching stores key and value activations in memory, requiring computation only for the newly generated single token ($\mathcal{O}(N)$ complexity per token).


from typing import Optional

import torch
import torch.nn as nn

from src.attention import MultiHeadAttention

# =====================================================================
# THEORY OF THE TRANSFORMER BLOCK & GPT (FOR BEGINNERS)
# =====================================================================
# A Transformer Block is a standard building block stacked repeatedly 
# (e.g. 6 to 96 times) to form a Transformer's depth.
# It contains:
#
# 1. Layer Normalization (LayerNorm):
#    - Normalizes the activations along the embedding dimension for each token.
#    - Formula: LN(x) = ((x - mean) / sqrt(var + eps)) * gamma + beta
#    - It helps stabilize and speed up training. We use pre-normalization 
#      (applying LayerNorm *before* passing inputs to Attention and FeedForward layers).
#
# 2. Residual (Skip) Connections:
#    - We add the input of a layer back to its output: Output = x + Layer(x).
#    - During backpropagation, gradients can flow directly through the '+' operation 
#      without getting shrunk. This solves the "vanishing gradient problem" in deep networks.
#
# 3. Feed-Forward Network (FFN):
#    - A simple multi-layer perceptron applied to each token position individually.
#    - Formula: FFN(x) = Max(0, x @ W1 + b1) @ W2 + b2  (using ReLU or GELU activation)
#    - This allows the model to perform computations on the extracted attention context.
#
# 4. Dropout:
#    - A regularization technique where we randomly set a fraction of activations to 0 
#      during training to prevent the model from over-fitting.
# =====================================================================

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm) implemented from scratch.
    Used in modern LLM architectures like Llama 3 & Mistral.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # RMS = sqrt(mean(x^2) + eps)
        variance = x.pow(2).mean(-1, keepdim=True)
        x_norm = x * torch.rsqrt(variance + self.eps)
        return self.weight * x_norm


class SwiGLUFeedForward(nn.Module):
    """
    SwiGLU (Swish-Gated Linear Unit) Feed-Forward Network.
    Formula: SwiGLU(x) = (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
    Standard FFN in modern LLMs.
    """
    def __init__(self, embed_dim: int, dropout: float = 0.0):
        super().__init__()
        hidden_dim = int(2 * (4 * embed_dim) / 3)  # Standard SwiGLU dimensional scaling
        self.w_gate = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SiLU(x * W_gate) * (x * W_up)
        out = nn.functional.silu(self.w_gate(x)) * self.w_up(x)
        out = self.w_down(out)
        return self.dropout(out)


class LayerNorm(nn.Module):
    """
    Custom implementation of Layer Normalization from scratch.
    """
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # Learnable scaling parameters (gamma) and shifting parameters (beta)
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (B, T, C)
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        # Normalize
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        # Scale and shift
        return self.gamma * x_norm + self.beta


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (MLP) applied to each token vector.
    """
    def __init__(self, embed_dim: int, dropout: float = 0.0):
        super().__init__()
        # Usually projected to 4 times the embedding dimension
        self.net = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),  # Gaussian Error Linear Unit (standard activation in GPT)
            nn.Linear(4 * embed_dim, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    A single Decoder Transformer Block supporting standard LayerNorm/FFN or modern RMSNorm/SwiGLU.
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, use_swiglu: bool = True, use_rope: bool = False):
        super().__init__()
        self.ln1: nn.Module
        self.ln2: nn.Module
        self.ffwd: nn.Module
        if use_swiglu:
            self.ln1 = RMSNorm(embed_dim)
            self.ln2 = RMSNorm(embed_dim)
            self.ffwd = SwiGLUFeedForward(embed_dim, dropout)
        else:
            self.ln1 = LayerNorm(embed_dim)
            self.ln2 = LayerNorm(embed_dim)
            self.ffwd = FeedForward(embed_dim, dropout)

        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout, use_rope=use_rope)

    def forward(self, x: torch.Tensor, kv_cache: Optional[tuple] = None) -> tuple:
        # Pre-LN structure with Residual Skip Connections
        attn_out, new_kv_cache = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + attn_out
        x = x + self.ffwd(self.ln2(x))
        return x, new_kv_cache



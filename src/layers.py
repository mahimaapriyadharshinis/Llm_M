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
    A single Decoder Transformer Block.
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.ln2 = LayerNorm(embed_dim)
        self.ffwd = FeedForward(embed_dim, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN structure with Residual Skip Connections
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

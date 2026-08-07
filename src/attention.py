import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# MATHEMATICAL DERIVATION OF ATTENTION (FOR BEGINNERS)
# =====================================================================
# Let's say we have an input embedding sequence X of shape (B, T, C).
# For each token, we project it into three different vectors:
# 1. Query (Q): "What information am I looking for?"
# 2. Key (K): "What information do I contain?"
# 3. Value (V): "The actual information I want to share."
#
# These are computed by linear projections:
# Q = X @ W_Q,  K = X @ W_K,  V = X @ W_V
#
# 1. Raw Attention Scores (Dot Product):
#    We multiply Q and K^T to see how much each token's Query matches every token's Key.
#    Score = Q @ K^T  (Shape: [B, T, T])
#
# 2. Scaling:
#    If the embedding dimension d_k is large, dot products grow large in magnitude, 
#    pushing softmax into regions with tiny gradients. We scale by dividing by sqrt(d_k).
#    Scaled Score = (Q @ K^T) / sqrt(d_k)
#
# 3. Causal Masking (For Decoder-only / GPT Models):
#    We do not want a token to look at future tokens (e.g., token 2 shouldn't see token 3).
#    So, we apply a mask to the upper-triangle of the scores, setting them to -infinity.
#    When we apply Softmax, e^(-inf) becomes 0, effectively blocking future communication.
#
# 4. Softmax (Attention Weights):
#    Weights = Softmax(Scaled Score)  (Forces weights to sum to 1 along rows)
#
# 5. Context Vectors:
#    Finally, we multiply the weights by the actual Values (V) to get the context-aware vector:
#    Output = Weights @ V  (Shape: [B, T, C])
# =====================================================================

class ScaleDotProductAttention(nn.Module):
    """
    Computes Scaled Dot-Product Attention, including optional causal masking.
    """
    def __init__(self, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> tuple:
        # Shapes: q: (B, num_heads, T, d_k), k: (B, num_heads, T, d_k), v: (B, num_heads, T, d_k)
        d_k = q.shape[-1]
        
        # 1 & 2. Dot product and scale
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # (B, num_heads, T, T)
        
        # 3. Apply causal mask if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        # 4. Softmax to turn scores into probabilities
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 5. Multiply weights by Values to produce final context vectors
        output = torch.matmul(attention_weights, v)  # (B, num_heads, T, d_k)
        
        return output, attention_weights


class CausalSelfAttention(nn.Module):
    """
    Single-head causal self-attention module.
    """
    def __init__(self, embed_dim: int, dropout: float = 0.0):
        super().__init__()
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attention = ScaleDotProductAttention(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        
        # Project inputs to Queries, Keys, and Values
        # Shape: (B, T, C)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Add a dummy head dimension for compatibility: (B, 1, T, C)
        q = q.unsqueeze(1)
        k = k.unsqueeze(1)
        v = v.unsqueeze(1)
        
        # Create lower-triangular causal mask: (T, T)
        # 1s where the model can look, 0s where it cannot (future tokens)
        causal_mask = torch.tril(torch.ones(T, T, device=x.device)).view(1, 1, T, T)
        
        # Compute attention
        out, _ = self.attention(q, k, v, mask=causal_mask)
        
        # Squeeze head dimension out and project back to embed_dim
        out = out.squeeze(1)  # (B, T, C)
        return self.out_proj(out)


class MultiHeadAttention(nn.Module):
    """
    Implements Multi-Head Causal Self-Attention supporting RoPE and KV Cache.
    """
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0, use_rope: bool = False):
        super().__init__()
        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.use_rope = use_rope
        
        # Single linear layers that handle all heads simultaneously
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attention = ScaleDotProductAttention(dropout)
        
        if self.use_rope:
            from src.embeddings import RotaryPositionalEmbedding
            self.rope = RotaryPositionalEmbedding(self.head_dim)
        
    def forward(self, x: torch.Tensor, kv_cache: tuple = None) -> tuple:
        B, T, C = x.shape
        
        # 1. Project to Q, K, V
        q = self.q_proj(x)  # (B, T, C)
        k = self.k_proj(x)  # (B, T, C)
        v = self.v_proj(x)  # (B, T, C)
        
        # 2. Reshape and Transpose to split embedding into multiple heads:
        # Shape change: (B, T, C) -> (B, T, num_heads, head_dim) -> (B, num_heads, T, head_dim)
        q = q.view(B, T, self.num_heads, self.head_dim)
        k = k.view(B, T, self.num_heads, self.head_dim)
        v = v.view(B, T, self.num_heads, self.head_dim)

        if self.use_rope:
            q = self.rope(q)
            k = self.rope(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Handle Key-Value (KV) Caching for fast generation
        if kv_cache is not None:
            prev_k, prev_v = kv_cache
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)
        new_kv_cache = (k, v)
        
        # 3. Create causal mask for sequence dimension
        total_T = k.shape[2]
        causal_mask = torch.tril(torch.ones(total_T, total_T, device=x.device))[-T:, :total_T].view(1, 1, T, total_T)
        
        # 4. Compute scaled dot-product attention on all heads in parallel
        out, _ = self.attention(q, k, v, mask=causal_mask)  # (B, num_heads, T, head_dim)
        
        # 5. Concatenate head outputs back together:
        # Transpose and reshape: (B, num_heads, T, head_dim) -> (B, T, num_heads, head_dim) -> (B, T, C)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        
        # 6. Apply final projection layer
        output = self.out_proj(out)
        return output, new_kv_cache


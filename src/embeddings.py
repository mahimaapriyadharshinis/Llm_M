import math

import matplotlib
import torch
import torch.nn as nn

matplotlib.use('Agg') # Headless backend for environments without GUI
import matplotlib.pyplot as plt

# =====================================================================
# THEORY OF EMBEDDINGS (FOR BEGINNERS)
# =====================================================================
# Tokenizer output is just a list of integer IDs: e.g. [5, 12, 45].
# But integer values have no algebraic meaning (ID 12 is not "greater" or "double" ID 6).
# 
# 1. Token Embeddings:
#    - We map each Token ID to a vector (a list of floating-point numbers) of size `d_model` (e.g., 128).
#    - These vectors are stored in an Embedding Matrix of size (vocab_size, d_model).
#    - During training, these numbers adjust so that words with similar meanings end up close together.
#
# 2. Positional Embeddings:
#    - Transformers process all tokens simultaneously (parallel processing). Because of this,
#      they have no built-in sense of order or position. "Dog bites man" and "Man bites dog"
#      look identical to attention layers.
#    - To solve this, we add a Positional Embedding vector to the Token Embedding vector.
#    - We can use learnable parameters or static sinusoidal functions (sines and cosines of different frequencies).
#
# Embedding Output = Token Embeddings + Positional Embeddings
# =====================================================================

class TokenEmbedding(nn.Module):
    """
    Looks up dense vectors of dimension embed_dim for token IDs.
    """
    def __init__(self, vocab_size: int, embed_dim: int):
        super().__init__()
        # nn.Embedding is essentially a lookup table of size (vocab_size, embed_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (Batch Size, Sequence Length)
        # Output shape: (Batch Size, Sequence Length, Embedding Dimension)
        return self.embedding(x)


class PositionalEmbedding(nn.Module):
    """
    Generates sinusoidal positional embeddings to give the model a sense of sequence order.
    Uses the formulas:
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
    def __init__(self, block_size: int, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Create a matrix of shape (block_size, embed_dim) representing positions
        pe = torch.zeros(block_size, embed_dim)
        
        # Positions: column vector of shape (block_size, 1) containing [0, 1, 2, ..., block_size-1]
        position = torch.arange(0, block_size, dtype=torch.float).unsqueeze(1)
        
        # Division term: 10000^(2i/d_model)
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim))
        
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer so it's saved in the state_dict but not updated by backpropagation
        self.pe: torch.Tensor
        self.register_buffer('pe', pe.unsqueeze(0))  # shape: (1, block_size, embed_dim)

    def forward(self, seq_len: int) -> torch.Tensor:
        # Returns positions matching the input sequence length: shape (1, seq_len, embed_dim)
        return self.pe[:, :seq_len, :]


class JointEmbedding(nn.Module):
    """
    Combines token embeddings and positional embeddings.
    """
    def __init__(self, vocab_size: int, embed_dim: int, block_size: int):
        super().__init__()
        self.token_emb = TokenEmbedding(vocab_size, embed_dim)
        self.pos_emb = PositionalEmbedding(block_size, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        # Sum both embeddings element-wise
        out = self.token_emb(x) + self.pos_emb(seq_len)
        return out


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE) as used in LLaMA, Mistral, and PaLM 2.
    RoPE encodes relative position by multiplying 2D vectors by a rotation matrix.
    """
    def __init__(self, dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, freqs)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
        self.freqs_cis: torch.Tensor
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        # x shape: (batch_size, seq_len, n_heads, head_dim)
        # start_pos is the absolute position of x[:, 0] in the full sequence -- this
        # must account for tokens already consumed into the KV cache, otherwise every
        # newly generated token gets rotated as if it were position 0.
        seq_len = x.shape[1]
        freqs_cis = self.freqs_cis[start_pos:start_pos + seq_len]
        return apply_rotary_emb(x, freqs_cis)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """
    Applies rotary embeddings to Query/Key tensor x.
    """
    x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.view(1, x.shape[1], 1, -1)
    x_out = torch.view_as_real(x_complex * freqs_cis).flatten(3)
    return x_out.type_as(x)


def plot_positional_embeddings(block_size: int = 128, embed_dim: int = 64, save_path: str = "embeddings_plot.png") -> None:
    """
    Plots the positional embedding matrix to visualize the sinusoidal patterns.
    """
    pe_layer = PositionalEmbedding(block_size, embed_dim)
    # Extract the registered buffer matrix (squeezing out the batch dimension)
    pe_matrix = pe_layer.pe.squeeze(0).numpy()
    
    plt.figure(figsize=(10, 8))
    plt.pcolormesh(pe_matrix, cmap='RdBu')
    plt.xlabel('Embedding Dimension Index')
    plt.ylabel('Sequence Position')
    plt.colorbar(label='Embedding Value')
    plt.title('Sinusoidal Positional Embeddings Visualized')
    plt.savefig(save_path)
    plt.close()
    print(f"Positional embedding visualization saved to: {save_path}")


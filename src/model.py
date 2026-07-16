import torch
import torch.nn as nn
from src.embeddings import JointEmbedding
from src.layers import TransformerBlock, LayerNorm

# =====================================================================
# THEORY OF THE GPT MODEL (FOR BEGINNERS)
# =====================================================================
# The GPT (Generative Pre-trained Transformer) is a Decoder-Only model.
#
# Process flow:
# Input Token IDs (B, T)
#      │
#      ▼
# [ Joint Embedding ] (Token + Positional) -> Shape (B, T, C)
#      │
#      ▼
# [ Stack of N Transformer Blocks ] -> Shape (B, T, C)
#      │
#      ▼
# [ Final LayerNorm ] -> Shape (B, T, C)
#      │
#      ▼
# [ Language Modeling Head ] -> Projects dimensions to vocab_size -> Shape (B, T, vocab_size)
#
# The output is a matrix of "logits" (unnormalized log probabilities) for every token
# index, representing the prediction distribution for the next token!
# =====================================================================

class GPT(nn.Module):
    """
    Decoder-Only GPT-style Transformer Language Model.
    """
    def __init__(self, vocab_size: int, embed_dim: int, block_size: int, num_heads: int, num_blocks: int, dropout: float = 0.0):
        super().__init__()
        self.block_size = block_size
        
        # 1. Input Joint Embeddings
        self.embedding = JointEmbedding(vocab_size, embed_dim, block_size)
        
        # 2. Stack of Transformer Decoder Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout) for _ in range(num_blocks)
        ])
        
        # 3. Final normalization layer
        self.ln_f = LayerNorm(embed_dim)
        
        # 4. Final classification head (mapping hidden features back to vocabulary space)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        
        # Weight tie representation vectors with predictions (Standard practice for LLMs)
        self.embedding.token_emb.embedding.weight = self.lm_head.weight
        
        # Initialize weights helper
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None) -> tuple:
        # idx shape: (Batch Size, Sequence Length)
        B, T = idx.shape
        
        # Check context bounds
        assert T <= self.block_size, f"Cannot process sequence of length {T}, maximum context block size is {self.block_size}"
        
        # Compute joint embeddings
        x = self.embedding(idx)  # (B, T, embed_dim)
        
        # Pass sequentially through stacked blocks
        for block in self.blocks:
            x = block(x)
            
        # Apply final LayerNorm
        x = self.ln_f(x)  # (B, T, embed_dim)
        
        # Project representation to logits
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        loss = None
        if targets is not None:
            # Shift predictions and targets to calculate cross-entropy next-token loss
            # Logits: (B, T, vocab_size) -> flattened to (B*T, vocab_size)
            # Targets: (B, T) -> flattened to (B*T)
            # We want to use prediction at token 't' to predict target at token 't+1'
            logits_flat = logits.view(-1, logits.shape[-1])
            targets_flat = targets.view(-1)
            loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
            
        return logits, loss

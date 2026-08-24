from typing import Optional

import torch
import torch.nn as nn

from src.embeddings import JointEmbedding
from src.layers import LayerNorm, RMSNorm, TransformerBlock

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
# [ Final LayerNorm / RMSNorm ] -> Shape (B, T, C)
#      │
#      ▼
# [ Language Modeling Head ] -> Projects dimensions to vocab_size -> Shape (B, T, vocab_size)
#
# The output is a matrix of "logits" (unnormalized log probabilities) for every token
# index, representing the prediction distribution for the next token!
# =====================================================================

class GPT(nn.Module):
    """
    Decoder-Only GPT-style Transformer Language Model with support for RoPE, RMSNorm, SwiGLU, and KV Cache.
    """
    def __init__(self, vocab_size: int, embed_dim: int, block_size: int, num_heads: int, num_blocks: int, dropout: float = 0.0, use_swiglu: bool = True, use_rope: bool = False):
        super().__init__()
        self.block_size = block_size
        self.use_rope = use_rope
        
        # 1. Input Joint Embeddings
        self.embedding = JointEmbedding(vocab_size, embed_dim, block_size)
        
        # 2. Stack of Transformer Decoder Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout, use_swiglu=use_swiglu, use_rope=use_rope) for _ in range(num_blocks)
        ])
        
        # 3. Final normalization layer
        self.ln_f = RMSNorm(embed_dim) if use_swiglu else LayerNorm(embed_dim)
        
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

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[list] = None,
        ignore_index: int = -100,
    ) -> tuple:
        # idx shape: (Batch Size, Sequence Length)
        B, T = idx.shape
        
        if kv_caches is None:
            kv_caches = [None] * len(self.blocks)
        new_kv_caches = []
        
        # Compute joint embeddings
        if self.use_rope:
            x = self.embedding.token_emb(idx)
        else:
            x = self.embedding(idx)  # (B, T, embed_dim)
        
        # Pass sequentially through stacked blocks
        for i, block in enumerate(self.blocks):
            x, new_kv_cache = block(x, kv_cache=kv_caches[i])
            new_kv_caches.append(new_kv_cache)
            
        # Apply final LayerNorm
        x = self.ln_f(x)  # (B, T, embed_dim)
        
        # Project representation to logits
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        loss = None
        if targets is not None:
            logits_flat = logits.view(-1, logits.shape[-1])
            targets_flat = targets.view(-1)
            # ignore_index=-100 lets SFT mask loss on prompt tokens (train_sft.py) --
            # pretraining never sets it, so cross_entropy behaves exactly as before.
            loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat, ignore_index=ignore_index)
            
        return logits, loss, new_kv_caches


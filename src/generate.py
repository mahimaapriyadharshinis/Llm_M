import torch
import torch.nn.functional as F

# =====================================================================
# THEORY OF DECODING STRATEGIES (FOR BEGINNERS)
# =====================================================================
# After training, the model outputs "logits" (raw scores) for the next token.
# To generate text, we select tokens step-by-step:
#
# 1. Greedy Decoding:
#    - Pick the token with the absolute highest probability.
#    - Pros: Fast and deterministic.
#    - Cons: Often gets stuck in repetitive loops (e.g. "the the the...").
#
# 2. Temperature Sampling:
#    - Divide logits by a temperature value before applying Softmax.
#    - High Temperature (> 1.0): flattens probabilities, making output more creative/random.
#    - Low Temperature (< 1.0): sharpens probabilities, making output more focused/predictable.
#
# 3. Top-K Sampling:
#    - Keep only the top K most likely tokens, setting others to probability 0.
#    - Prevents the model from picking completely nonsensical words.
#
# 4. Top-P (Nucleus) Sampling:
#    - Keep the smallest set of tokens whose cumulative probability exceeds threshold P (e.g. 0.9).
#    - Dynamically expands or shrinks the pool of candidates based on model confidence.
# =====================================================================

@torch.no_grad()
def generate_text(
    model: torch.nn.Module, 
    idx: torch.Tensor, 
    max_new_tokens: int, 
    block_size: int,
    strategy: str = "greedy",
    temperature: float = 1.0,
    top_k: int = None,
    top_p: float = None
) -> torch.Tensor:
    """
    Generates new tokens given a starting prompt sequence (idx).
    
    Args:
        model: The trained GPT architecture.
        idx: Starting token sequence IDs of shape (1, seq_len).
        max_new_tokens: Number of tokens to generate.
        block_size: Max context length the model supports.
        strategy: "greedy" or "sample".
        temperature: Temperature scaling factor.
        top_k: Top-K filtering count.
        top_p: Top-P nucleus filtering ratio.
    """
    model.eval()
    
    for _ in range(max_new_tokens):
        # Crop context sequence to the last block_size tokens
        idx_cond = idx[:, -block_size:]
        
        # Get predictions
        logits, _ = model(idx_cond)
        
        # Focus only on the logits of the last token in the sequence
        logits = logits[:, -1, :] / temperature  # (1, vocab_size)
        
        if strategy == "greedy":
            # Pick token with maximum score
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            # Apply Top-K filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
                
            # Apply Top-P (Nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Mask out tokens beyond cumulative probability threshold P
                sorted_indices_to_remove = cumulative_probs > top_p
                # Shift mask right to keep the first token that crossed the threshold
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False
                
                # Map mask back to original indices
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('inf')

            # Convert scaled logits to probabilities
            probs = F.softmax(logits, dim=-1)
            # Sample from probability distribution
            next_token = torch.multinomial(probs, num_samples=1)
            
        # Append generated token to sequence
        idx = torch.cat((idx, next_token), dim=1)
        
    return idx

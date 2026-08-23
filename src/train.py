import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import math
import argparse
import pickle
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.config import *
from src.data_loader import split_dataset
from src.tokenizer import CharacterTokenizer, SimpleBPETokenizer
from src.data_loader_batch import MiniBatchDataLoader
from src.model import GPT
from src.generate import generate_text


# =====================================================================
# COSINE ANNEALING LEARNING RATE DECAY WITH WARMUP (FROM SCRATCH)
# =====================================================================
# Formula:
# During warmup (step < warmup_steps): lr = max_lr * (step / warmup_steps)
# After warmup: lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * (step - warmup) / (max_steps - warmup)))
# =====================================================================

def get_lr(step: int, max_steps: int, max_lr: float = 3e-4, min_lr: float = 3e-5, warmup_steps: int = 100) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def estimate_loss(model: torch.nn.Module, train_loader: MiniBatchDataLoader, val_loader: MiniBatchDataLoader, batch_size: int, block_size: int) -> dict:
    """
    Evaluates loss over training and validation sets by averaging multiple batches
    to get a stable measurement.
    """
    out = {}
    model.eval()
    for split, loader in [('train', train_loader), ('val', val_loader)]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            x, y = loader.get_batch(batch_size, block_size)
            _, loss, _ = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out



def plot_metrics(train_losses: list, val_losses: list, eval_steps: list, save_path: str = "metrics_plot.png") -> None:
    """
    Plots training loss, validation loss, and perplexity curves.
    """
    train_ppl = [np.exp(loss) for loss in train_losses]
    val_ppl = [np.exp(loss) for loss in val_losses]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. Loss Plot
    ax1.plot(eval_steps, train_losses, label='Train Loss', color='#1f77b4', linewidth=2)
    ax1.plot(eval_steps, val_losses, label='Val Loss', color='#ff7f0e', linewidth=2)
    ax1.set_xlabel('Iterations')
    ax1.set_ylabel('Cross-Entropy Loss')
    ax1.set_title('Training & Validation Loss Curves')
    ax1.grid(True, linestyle='--', alpha=0.6)
    ax1.legend()
    
    # 2. Perplexity Plot
    ax2.plot(eval_steps, train_ppl, label='Train Perplexity', color='#2ca02c', linewidth=2)
    ax2.plot(eval_steps, val_ppl, label='Val Perplexity', color='#d62728', linewidth=2)
    ax2.set_xlabel('Iterations')
    ax2.set_ylabel('Perplexity (PPL)')
    ax2.set_title('Model Perplexity')
    ax2.grid(True, linestyle='--', alpha=0.6)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Metrics plot successfully saved to: {save_path}")


def train_model(tokenizer_type: str = "bpe", max_iters: int = 1500, eval_interval: int = 150) -> None:
    """
    Main training execution function.
    """
    # 1. Set up data tools & custom tokenizer
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        full_text = f.read()
    
    tokenizer_path = "bpe_tokenizer.pkl"
    if tokenizer_type == "tiktoken":
        import tiktoken
        tokenizer = tiktoken.get_encoding("gpt2")
        vocab_size = tokenizer.n_vocab
    elif tokenizer_type == "bpe":
        if os.path.exists(tokenizer_path):
            print("Loading pre-trained custom SimpleBPETokenizer...")
            with open(tokenizer_path, "rb") as tf:
                tokenizer = pickle.load(tf)
        else:
            print("Training custom SimpleBPETokenizer from scratch on dataset...")
            tokenizer = SimpleBPETokenizer(full_text, target_vocab_size=1000)
            with open(tokenizer_path, "wb") as tf:
                pickle.dump(tokenizer, tf)
            print(f"BPE Tokenizer trained and saved to {tokenizer_path}")
        vocab_size = tokenizer.vocab_size
    elif tokenizer_type == "word":
        from src.tokenizer import WordTokenizer
        tokenizer = WordTokenizer(full_text)
        vocab_size = tokenizer.vocab_size
    else:
        tokenizer = CharacterTokenizer(full_text)
        vocab_size = tokenizer.vocab_size


    print(f"Tokenizer type: {tokenizer_type.upper()} | Vocab Size: {vocab_size}")

    print("Initializing DataLoader structures...")
    train_loader = MiniBatchDataLoader(tokenizer, is_train=True)
    val_loader = MiniBatchDataLoader(tokenizer, is_train=False)

    # 2. GPT Architecture (hyperparameters live in src/config.py, not here)
    embed_dim = EMBED_DIM
    num_heads = NUM_HEADS
    num_blocks = NUM_BLOCKS
    block_size = BLOCK_SIZE
    batch_size = BATCH_SIZE
    use_swiglu = True
    use_rope = True

    print(f"Creating GPT Model (Vocab: {vocab_size}, Dim: {embed_dim}, Heads: {num_heads}, Blocks: {num_blocks}, SwiGLU: {use_swiglu}, RoPE: {use_rope})")
    model = GPT(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        block_size=block_size,
        num_heads=num_heads,
        num_blocks=num_blocks,
        dropout=DROPOUT,
        use_swiglu=use_swiglu,
        use_rope=use_rope
    )
    model.to(DEVICE)
    
    # 3. Setup optimizer & LR scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    
    # Tracking lists
    train_losses = []
    val_losses = []
    eval_steps = []
    
    print(f"Starting training loop for {max_iters} iterations...")
    for iter_step in range(max_iters + 1):
        # Update learning rate according to Cosine Decay with Warmup
        lr = get_lr(iter_step, max_steps=max_iters, max_lr=LEARNING_RATE, min_lr=LEARNING_RATE/10, warmup_steps=100)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
            
        # Periodically evaluate loss and save metrics
        if iter_step % eval_interval == 0:
            losses = estimate_loss(model, train_loader, val_loader, batch_size, block_size)
            train_losses.append(losses['train'])
            val_losses.append(losses['val'])
            eval_steps.append(iter_step)
            ppl_val = np.exp(losses['val'])
            print(f"Step {iter_step:5d} | LR: {lr:.6f} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | Val Perplexity: {ppl_val:.2f}")
            
            # Print a quick sample generation snippet
            prompt = "ROMEO:"
            prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
            gen_ids = generate_text(model, prompt_ids, max_new_tokens=40, block_size=block_size, strategy="sample", temperature=0.8)
            print(f"   [Generated Sample]: \"{tokenizer.decode(gen_ids[0].tolist())}\"\n")
            
        # Get next random batch
        xb, yb = train_loader.get_batch(batch_size, block_size)
        
        # Forward pass and calculate loss
        logits, loss, _ = model(xb, yb)

        
        # Zero gradients, backward pass, and update weights
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
    # Generate evaluation plots
    try:
        plot_metrics(train_losses, val_losses, eval_steps, "metrics_plot.png")
    except Exception as e:
        print(f"Warning: Could not save plot: {e}")
    
    # Final text generation demo using different strategies
    print("\n" + "="*50)
    print("FINAL TEXT GENERATION SAMPLES")
    print("="*50)
    
    prompt = "ROMEO:\n"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    
    # Greedy
    greedy_ids = generate_text(model, prompt_ids, max_new_tokens=100, block_size=block_size, strategy="greedy")
    print(f"\n--- [Greedy Decoding] ---\n{tokenizer.decode(greedy_ids[0].tolist())}\n")
    
    # Temperature 0.7 + Top-K 20 + Top-P 0.9
    temp_ids = generate_text(model, prompt_ids, max_new_tokens=100, block_size=block_size, strategy="sample", temperature=0.7, top_k=20, top_p=0.9)
    print(f"\n--- [Temperature Sampling (0.7, Top-K 20, Top-P 0.9)] ---\n{tokenizer.decode(temp_ids[0].tolist())}\n")
    
    # Save checkpoint
    checkpoint_path = "model_checkpoint.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'vocab_size': vocab_size,
        'embed_dim': embed_dim,
        'num_heads': num_heads,
        'num_blocks': num_blocks,
        'block_size': block_size,
        'tokenizer_type': tokenizer_type,
        'use_swiglu': use_swiglu,
        'use_rope': use_rope
    }, checkpoint_path)
    print(f"Trained model weights and config saved successfully to: {checkpoint_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom GPT model from scratch")
    parser.add_argument("--tokenizer", type=str, default="bpe", choices=["bpe", "char", "word", "tiktoken"], help="Tokenizer type")
    parser.add_argument("--iters", type=int, default=1000, help="Training iterations")
    parser.add_argument("--eval_interval", type=int, default=100, help="Evaluation step interval")
    args = parser.parse_args()
    
    train_model(tokenizer_type=args.tokenizer, max_iters=args.iters, eval_interval=args.eval_interval)




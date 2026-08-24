import argparse
import math
import os
import pickle
import time
from typing import Any, Optional

import matplotlib
import numpy as np
import torch

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.config import (
    BATCH_SIZE,
    BLOCK_SIZE,
    DATASET_PATH,
    DEVICE,
    DROPOUT,
    EMBED_DIM,
    EVAL_ITERS,
    LEARNING_RATE,
    NUM_BLOCKS,
    NUM_HEADS,
)
from src.data_loader_batch import MiniBatchDataLoader
from src.generate import generate_text
from src.model import GPT
from src.tokenizer import CharacterTokenizer, SimpleBPETokenizer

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


def train_model(
    tokenizer_type: str = "bpe",
    max_iters: int = 1500,
    eval_interval: int = 150,
    embed_dim: Optional[int] = None,
    num_heads: Optional[int] = None,
    num_blocks: Optional[int] = None,
    block_size: Optional[int] = None,
    batch_size: Optional[int] = None,
    use_swiglu: bool = True,
    use_rope: bool = True,
    checkpoint_path: str = "model_checkpoint.pt",
    tokenizer_path: str = "bpe_tokenizer.pkl",
    metrics_plot_path: str = "metrics_plot.png",
    save_checkpoint: bool = True,
    save_plot: bool = True,
    verbose: bool = True,
    use_wandb: bool = False,
    wandb_project: str = "llmmodel",
) -> dict:
    """
    Main training execution function. Architecture args default to src/config.py
    values when not given. Returns a dict of final metrics so callers (e.g. an
    ablation script) can compare runs programmatically instead of scraping stdout.

    use_wandb requires `pip install wandb` and being logged in (`wandb login`);
    if either is missing this degrades to a printed warning, not a crash.
    """
    wandb_run = None
    if use_wandb:
        try:
            import wandb
            wandb_run = wandb.init(project=wandb_project, config={
                "tokenizer_type": tokenizer_type, "max_iters": max_iters,
                "use_swiglu": use_swiglu, "use_rope": use_rope,
                "embed_dim": embed_dim, "num_heads": num_heads,
                "num_blocks": num_blocks, "block_size": block_size,
                "batch_size": batch_size,
            })
        except ImportError:
            print("Warning: --wandb was requested but the `wandb` package isn't installed "
                  "(pip install wandb). Continuing without experiment tracking.")
        except Exception as e:
            print(f"Warning: wandb.init() failed ({e}). Continuing without experiment tracking. "
                  "Run `wandb login` first if you haven't.")

    # 1. Set up data tools & custom tokenizer
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        full_text = f.read()

    # tokenizer's concrete type depends on tokenizer_type (tiktoken's Encoding vs. our
    # from-scratch tokenizer classes, which share no common base class)
    tokenizer: Any
    if tokenizer_type == "tiktoken":
        import tiktoken
        tokenizer = tiktoken.get_encoding("gpt2")
        vocab_size = tokenizer.n_vocab
    elif tokenizer_type == "bpe":
        if os.path.exists(tokenizer_path):
            if verbose:
                print("Loading pre-trained custom SimpleBPETokenizer...")
            with open(tokenizer_path, "rb") as tf:
                tokenizer = pickle.load(tf)
        else:
            if verbose:
                print("Training custom SimpleBPETokenizer from scratch on dataset...")
            tokenizer = SimpleBPETokenizer(full_text, target_vocab_size=1000)
            with open(tokenizer_path, "wb") as tf:
                pickle.dump(tokenizer, tf)
            if verbose:
                print(f"BPE Tokenizer trained and saved to {tokenizer_path}")
        vocab_size = tokenizer.vocab_size
    elif tokenizer_type == "word":
        from src.tokenizer import WordTokenizer
        tokenizer = WordTokenizer(full_text)
        vocab_size = tokenizer.vocab_size
    else:
        tokenizer = CharacterTokenizer(full_text)
        vocab_size = tokenizer.vocab_size

    if verbose:
        print(f"Tokenizer type: {tokenizer_type.upper()} | Vocab Size: {vocab_size}")
        print("Initializing DataLoader structures...")
    train_loader = MiniBatchDataLoader(tokenizer, is_train=True)
    val_loader = MiniBatchDataLoader(tokenizer, is_train=False)

    # 2. GPT Architecture (hyperparameters default to src/config.py, overridable per call)
    embed_dim = embed_dim or EMBED_DIM
    num_heads = num_heads or NUM_HEADS
    num_blocks = num_blocks or NUM_BLOCKS
    block_size = block_size or BLOCK_SIZE
    batch_size = batch_size or BATCH_SIZE

    if verbose:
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
    num_params = sum(p.numel() for p in model.parameters())

    # 3. Setup optimizer & LR scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)

    # Tracking lists
    train_losses = []
    val_losses = []
    eval_steps = []

    if verbose:
        print(f"Starting training loop for {max_iters} iterations...")
    start_time = time.time()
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
            if verbose:
                print(f"Step {iter_step:5d} | LR: {lr:.6f} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | Val Perplexity: {ppl_val:.2f}")
            if wandb_run is not None:
                wandb_run.log({
                    "train_loss": losses['train'], "val_loss": losses['val'],
                    "val_perplexity": ppl_val, "lr": lr,
                }, step=iter_step)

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

    elapsed_seconds = time.time() - start_time

    # Generate evaluation plots
    if save_plot:
        try:
            plot_metrics(train_losses, val_losses, eval_steps, metrics_plot_path)
        except Exception as e:
            print(f"Warning: Could not save plot: {e}")

    if verbose:
        # Final text generation demo using different strategies
        print("\n" + "="*50)
        print("FINAL TEXT GENERATION SAMPLES")
        print("="*50)

        prompt = "ROMEO:\n"
        prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)

        greedy_ids = generate_text(model, prompt_ids, max_new_tokens=100, block_size=block_size, strategy="greedy")
        print(f"\n--- [Greedy Decoding] ---\n{tokenizer.decode(greedy_ids[0].tolist())}\n")

        temp_ids = generate_text(model, prompt_ids, max_new_tokens=100, block_size=block_size, strategy="sample", temperature=0.7, top_k=20, top_p=0.9)
        print(f"\n--- [Temperature Sampling (0.7, Top-K 20, Top-P 0.9)] ---\n{tokenizer.decode(temp_ids[0].tolist())}\n")

    if save_checkpoint:
        os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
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
        if verbose:
            print(f"Trained model weights and config saved successfully to: {checkpoint_path}")

    if wandb_run is not None:
        wandb_run.finish()

    return {
        'tokenizer_type': tokenizer_type,
        'vocab_size': vocab_size,
        'use_swiglu': use_swiglu,
        'use_rope': use_rope,
        'embed_dim': embed_dim,
        'num_heads': num_heads,
        'num_blocks': num_blocks,
        'block_size': block_size,
        'num_params': num_params,
        'max_iters': max_iters,
        'elapsed_seconds': elapsed_seconds,
        'final_train_loss': train_losses[-1],
        'final_val_loss': val_losses[-1],
        'final_val_ppl': float(np.exp(val_losses[-1])),
        'best_val_loss': min(val_losses),
        'best_val_ppl': float(np.exp(min(val_losses))),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'eval_steps': eval_steps,
    }



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train custom GPT model from scratch")
    parser.add_argument("--tokenizer", type=str, default="bpe", choices=["bpe", "char", "word", "tiktoken"], help="Tokenizer type")
    parser.add_argument("--iters", type=int, default=1000, help="Training iterations")
    parser.add_argument("--eval_interval", type=int, default=100, help="Evaluation step interval")
    parser.add_argument("--wandb", action="store_true", help="Log metrics to Weights & Biases (requires `pip install wandb` and `wandb login`)")
    parser.add_argument("--wandb_project", type=str, default="llmmodel", help="W&B project name")
    args = parser.parse_args()

    train_model(
        tokenizer_type=args.tokenizer, max_iters=args.iters, eval_interval=args.eval_interval,
        use_wandb=args.wandb, wandb_project=args.wandb_project,
    )




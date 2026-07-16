import os
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.config import *
from src.data_loader import split_dataset
from src.tokenizer import CharacterTokenizer
from src.data_loader_batch import MiniBatchDataLoader
from src.model import GPT
from src.generate import generate_text

# =====================================================================
# THEORY OF EVALUATION: PERPLEXITY (FOR BEGINNERS)
# =====================================================================
# During training, we monitor:
# 1. Cross-Entropy Loss: How well the model predicts the correct next token.
# 2. Perplexity (PPL):
#    - Formula: Perplexity = exp(Loss)
#    - Intuition: Perplexity measures the model's uncertainty.
#      If perplexity is 10, it means the model is as confused as if it had
#      to pick between 10 random options for the next word.
#      Lower perplexity = higher confidence and better prediction.
# =====================================================================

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
            _, loss = model(x, y)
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


def train_model() -> None:
    """
    Main training execution function.
    """
    # 1. Set up data tools
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        full_text = f.read()
    
    tokenizer = CharacterTokenizer(full_text)
    vocab_size = tokenizer.vocab_size
    
    print("Initializing DataLoader structures...")
    train_loader = MiniBatchDataLoader(tokenizer, is_train=True)
    val_loader = MiniBatchDataLoader(tokenizer, is_train=False)
    
    # 2. Instantiate Model
    # Since we are running locally on CPU/standard machines, let's use a 
    # slightly scaled-down model configuration to allow fast training execution
    micro_embed_dim = 128
    micro_num_heads = 4
    micro_num_blocks = 3
    micro_block_size = 64
    micro_batch_size = 32
    
    # Override batch size in loader for this run
    global BATCH_SIZE, BLOCK_SIZE
    BATCH_SIZE = micro_batch_size
    BLOCK_SIZE = micro_block_size
    
    print(f"Creating GPT Model (Vocab: {vocab_size}, Dim: {micro_embed_dim}, Heads: {micro_num_heads}, Blocks: {micro_num_blocks})")
    model = GPT(
        vocab_size=vocab_size,
        embed_dim=micro_embed_dim,
        block_size=micro_block_size,
        num_heads=micro_num_heads,
        num_blocks=micro_num_blocks,
        dropout=DROPOUT
    )
    model.to(DEVICE)
    
    # 3. Setup optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # Tracking lists
    train_losses = []
    val_losses = []
    eval_steps = []
    
    # Quick fast-run hyperparameter scale-down for training demonstration
    demo_max_iters = 1000
    demo_eval_interval = 100
    
    print(f"Starting training loop for {demo_max_iters} iterations...")
    for iter_step in range(demo_max_iters + 1):
        
        # Periodically evaluate loss and save metrics
        if iter_step % demo_eval_interval == 0:
            losses = estimate_loss(model, train_loader, val_loader, micro_batch_size, micro_block_size)
            train_losses.append(losses['train'])
            val_losses.append(losses['val'])
            eval_steps.append(iter_step)
            ppl_val = np.exp(losses['val'])
            print(f"Step {iter_step:5d} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f} | Val Perplexity: {ppl_val:.2f}")
            
            # Print a quick sample generation snippet to see improvement
            context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)  # BOS/new-line token
            gen_ids = generate_text(model, context, max_new_tokens=40, block_size=micro_block_size, strategy="sample", temperature=0.8)
            print(f"   [Generated Sample]: \"{tokenizer.decode(gen_ids[0].tolist())}\"\n")
            
        # Get next random batch
        xb, yb = train_loader.get_batch(micro_batch_size, micro_block_size)
        
        # Forward pass and calculate loss
        logits, loss = model(xb, yb)
        
        # Zero gradients, backward pass, and update weights
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
    # Generate evaluation plots
    plot_metrics(train_losses, val_losses, eval_steps, "C:/Users/mahim/.gemini/antigravity/brain/7f6142eb-9ffe-45aa-a2bb-dc93a3513076/metrics_plot.png")
    
    # Final text generation demo using different strategies
    print("\n" + "="*50)
    print("FINAL TEXT GENERATION SAMPLES")
    print("="*50)
    
    prompt = "ROMEO:\n"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
    
    # Greedy
    greedy_ids = generate_text(model, prompt_ids, max_new_tokens=150, block_size=micro_block_size, strategy="greedy")
    print(f"\n--- [Greedy Decoding] ---\n{tokenizer.decode(greedy_ids[0].tolist())}\n")
    
    # Temperature 0.7
    temp_ids = generate_text(model, prompt_ids, max_new_tokens=150, block_size=micro_block_size, strategy="sample", temperature=0.7)
    print(f"\n--- [Temperature Sampling (0.7)] ---\n{tokenizer.decode(temp_ids[0].tolist())}\n")
    
    # Top-K & Top-P Sampling
    topp_ids = generate_text(model, prompt_ids, max_new_tokens=150, block_size=micro_block_size, strategy="sample", temperature=0.8, top_k=10, top_p=0.9)
    print(f"\n--- [Top-K (10) & Top-P (0.9) Sampling] ---\n{tokenizer.decode(topp_ids[0].tolist())}\n")


if __name__ == "__main__":
    train_model()

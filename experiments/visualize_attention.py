"""
Visualizes per-head causal self-attention weights from the trained checkpoint for a
sample prompt. Useful for sanity-checking that attention actually looks causal
(strictly lower-triangular) and for showing *what* the model is doing, not just
that it runs.

Usage: python experiments/visualize_attention.py ["your prompt here"]
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from src.checkpoint import load_trained_model
from src.config import DATASET_PATH, DEVICE


def get_token_labels(tokenizer, prompt: str) -> tuple:
    """Best-effort per-token string labels for axis ticks, tokenizer-agnostic."""
    ids = tokenizer.encode(prompt)
    labels = []
    for tid in ids:
        if hasattr(tokenizer, "itos"):
            labels.append(tokenizer.itos.get(tid, "?"))
        else:
            # tiktoken and similar: decode each id individually
            labels.append(tokenizer.decode([tid]))
    return ids, labels


def main():
    prompt = sys.argv[1] if len(sys.argv) > 1 else "ROMEO:\nWhat light through yonder window breaks?"

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset_text = f.read()

    model, tokenizer, block_size = load_trained_model(dataset_text=dataset_text)
    ids, labels = get_token_labels(tokenizer, prompt)
    ids = ids[:block_size]
    labels = labels[:block_size]

    # Capture attention weights via forward hooks instead of changing the model's
    # return signature (which train.py/generate.py depend on staying (logits, loss, kv_cache)).
    captured = []

    def make_hook(layer_idx):
        def hook(module, inputs, output):
            _, attn_weights = output
            captured.append((layer_idx, attn_weights.detach()))
        return hook

    handles = []
    for i, block in enumerate(model.blocks):
        handles.append(block.attn.attention.register_forward_hook(make_hook(i)))

    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        model(idx)

    for h in handles:
        h.remove()

    captured.sort(key=lambda x: x[0])
    num_layers = len(captured)
    num_heads = captured[0][1].shape[1]
    seq_len = len(ids)

    fig, axes = plt.subplots(num_layers, num_heads, figsize=(2.2 * num_heads, 2.2 * num_layers))
    if num_layers == 1:
        axes = axes.reshape(1, -1)

    for layer_idx, attn_weights in captured:
        for head_idx in range(num_heads):
            ax = axes[layer_idx, head_idx]
            weights = attn_weights[0, head_idx, :seq_len, :seq_len].cpu().numpy()
            ax.imshow(weights, cmap="viridis", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if layer_idx == 0:
                ax.set_title(f"Head {head_idx}", fontsize=9)
            if head_idx == 0:
                ax.set_ylabel(f"Layer {layer_idx}", fontsize=9)

    fig.suptitle(f"Attention weights for prompt: {prompt!r}", fontsize=11)
    plt.tight_layout()

    out_path = os.path.join(os.path.dirname(__file__), "attention_heatmap.png")
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved attention heatmap ({num_layers} layers x {num_heads} heads, seq_len={seq_len}) to {out_path}")
    print(f"Tokens: {labels}")


if __name__ == "__main__":
    main()

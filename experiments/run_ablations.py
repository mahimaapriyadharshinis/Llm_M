import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.train import train_model

# =====================================================================
# ABLATION STUDY
# =====================================================================
# Isolates the effect of individual architectural choices (RoPE vs sinusoidal
# positions, SwiGLU+RMSNorm vs GELU+LayerNorm, and tokenizer granularity) by
# training otherwise-identical small models and comparing validation loss.
#
# Deliberately uses a scaled-down architecture (not src/config.py's full
# training config) so all 5 runs finish in a few minutes on CPU. Trends
# should transfer directionally to the full-size model, but absolute loss
# values here are not comparable to model_checkpoint.pt's numbers.
#
# NOTE on tokenizer comparisons: word/BPE tokenizers have much larger
# vocabularies than the character tokenizer, so cross-entropy loss (and
# perplexity, which is exp(loss)) is not directly comparable across
# tokenizers -- a word-level model predicting over ~13k classes starts from
# a much higher loss than a char-level model predicting over ~69 classes.
# The tokenizer runs are included to show *that* effect concretely, not to
# claim one tokenizer is unconditionally "better" than another.
# =====================================================================

ABLATION_ARCH = dict(embed_dim=96, num_heads=4, num_blocks=3, block_size=64, batch_size=16)
MAX_ITERS = 1200
EVAL_INTERVAL = 100

RUNS = [
    {
        "name": "baseline_rope_swiglu_char",
        "description": "RoPE + SwiGLU/RMSNorm, char tokenizer (matches train.py's default architecture)",
        "tokenizer_type": "char",
        "use_rope": True,
        "use_swiglu": True,
    },
    {
        "name": "sinusoidal_instead_of_rope",
        "description": "Sinusoidal positional embeddings instead of RoPE (everything else identical to baseline)",
        "tokenizer_type": "char",
        "use_rope": False,
        "use_swiglu": True,
    },
    {
        "name": "gelu_layernorm_instead_of_swiglu",
        "description": "GELU FeedForward + LayerNorm instead of SwiGLU + RMSNorm (everything else identical to baseline)",
        "tokenizer_type": "char",
        "use_rope": True,
        "use_swiglu": False,
    },
    {
        "name": "word_tokenizer",
        "description": "Same architecture as baseline, but word-level tokenizer (~13k vocab vs ~69 for char)",
        "tokenizer_type": "word",
        "use_rope": True,
        "use_swiglu": True,
    },
    {
        "name": "bpe_tokenizer",
        "description": "Same architecture as baseline, but the from-scratch BPE tokenizer (~1k vocab)",
        "tokenizer_type": "bpe",
        "use_rope": True,
        "use_swiglu": True,
    },
]


def main():
    artifacts_dir = os.path.join(os.path.dirname(__file__), "artifacts")
    os.makedirs(artifacts_dir, exist_ok=True)

    results = []
    for run in RUNS:
        print("\n" + "=" * 70)
        print(f"RUN: {run['name']} -- {run['description']}")
        print("=" * 70)

        kwargs = dict(
            tokenizer_type=run["tokenizer_type"],
            max_iters=MAX_ITERS,
            eval_interval=EVAL_INTERVAL,
            use_swiglu=run["use_swiglu"],
            use_rope=run["use_rope"],
            save_checkpoint=False,
            save_plot=False,
            verbose=False,
            **ABLATION_ARCH,
        )
        if run["tokenizer_type"] == "bpe":
            kwargs["tokenizer_path"] = os.path.join(artifacts_dir, "bpe_tokenizer_ablation.pkl")

        metrics = train_model(**kwargs)
        metrics["name"] = run["name"]
        metrics["description"] = run["description"]
        results.append(metrics)

        print(f"-> final_val_loss={metrics['final_val_loss']:.4f}  "
              f"best_val_ppl={metrics['best_val_ppl']:.2f}  "
              f"params={metrics['num_params']:,}  "
              f"time={metrics['elapsed_seconds']:.1f}s")

    # Save raw results
    results_path = os.path.join(os.path.dirname(__file__), "results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nRaw results saved to {results_path}")

    # Comparison plot: validation loss curves for all runs
    plt.figure(figsize=(10, 6))
    for r in results:
        plt.plot(r["eval_steps"], r["val_losses"], label=r["name"], linewidth=2)
    plt.xlabel("Iterations")
    plt.ylabel("Validation Cross-Entropy Loss")
    plt.title("Ablation Study: Validation Loss by Configuration")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plot_path = os.path.join(os.path.dirname(__file__), "ablation_comparison.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Comparison plot saved to {plot_path}")

    # Markdown summary table
    md_lines = [
        "| Run | Description | Vocab | Params | Final Val Loss | Best Val PPL | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| `{r['name']}` | {r['description']} | {r['vocab_size']:,} | {r['num_params']:,} | "
            f"{r['final_val_loss']:.4f} | {r['best_val_ppl']:.2f} | {r['elapsed_seconds']:.1f} |"
        )
    md_path = os.path.join(os.path.dirname(__file__), "results.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Markdown table saved to {md_path}")


if __name__ == "__main__":
    main()

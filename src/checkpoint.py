import os
import pickle

import torch

from src.config import DEVICE
from src.tokenizer import CharacterTokenizer, WordTokenizer

DEFAULT_CHECKPOINT_PATH = "model_checkpoint.pt"
DEFAULT_TOKENIZER_PATH = "bpe_tokenizer.pkl"


def load_tokenizer(tokenizer_type: str, dataset_text: str, tokenizer_path: str = DEFAULT_TOKENIZER_PATH):
    """
    Reconstructs the tokenizer matching a given tokenizer_type. For 'bpe', the learned
    merges must be loaded from tokenizer_path since they can't be rebuilt from text alone.
    """
    if tokenizer_type == "tiktoken":
        import tiktoken
        return tiktoken.get_encoding("gpt2")
    if tokenizer_type == "bpe":
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(
                f"BPE tokenizer file not found at {tokenizer_path}. Retrain the model to regenerate it."
            )
        with open(tokenizer_path, "rb") as f:
            return pickle.load(f)
    if tokenizer_type == "word":
        return WordTokenizer(dataset_text)
    return CharacterTokenizer(dataset_text)


def load_trained_model(
    checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
    tokenizer_path: str = DEFAULT_TOKENIZER_PATH,
    dataset_text: str = "",
):
    """
    Loads a GPT model and its matching tokenizer from a checkpoint saved by train.py.
    Reconstructs the exact architecture (including RoPE/SwiGLU flags) the checkpoint
    was trained with, so generation matches what was actually trained.

    Raises FileNotFoundError if no checkpoint exists at checkpoint_path.
    """
    from src.model import GPT

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"No checkpoint found at {checkpoint_path}. Run 'python src/train.py' first."
        )

    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    tokenizer_type = checkpoint.get("tokenizer_type", "char")
    tokenizer = load_tokenizer(tokenizer_type, dataset_text, tokenizer_path)

    model = GPT(
        vocab_size=checkpoint["vocab_size"],
        embed_dim=checkpoint["embed_dim"],
        block_size=checkpoint["block_size"],
        num_heads=checkpoint["num_heads"],
        num_blocks=checkpoint["num_blocks"],
        use_swiglu=checkpoint.get("use_swiglu", True),
        use_rope=checkpoint.get("use_rope", True),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    return model, tokenizer, checkpoint["block_size"]

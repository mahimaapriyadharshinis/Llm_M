"""
Generates from the base (pretrained-only) checkpoint and the SFT checkpoint on the
same instruction prompt, side by side. This is the actual demonstration that SFT
changed the model's behavior, not just its loss number.

Usage: python experiments/compare_base_vs_sft.py [CHARACTER_NAME]
"""
import sys

import torch

from src.checkpoint import load_trained_model
from src.config import DATASET_PATH
from src.generate import generate_text
from src.train_sft import SFT_CHECKPOINT_PATH


def generate(model, tokenizer, block_size, prompt: str) -> str:
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    out = generate_text(model, ids, max_new_tokens=60, block_size=block_size, strategy="sample", temperature=0.7, top_k=40, top_p=0.9)
    return tokenizer.decode(out[0].tolist())


def main():
    character = sys.argv[1] if len(sys.argv) > 1 else "ROMEO"
    prompt = f"DIRECTOR:\nSpeak as {character.upper()}.\n\n"

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset_text = f.read()

    print(f"Prompt:\n{prompt!r}\n")

    print("=" * 70)
    print("BASE MODEL (pretraining only -- never saw the DIRECTOR: instruction format)")
    print("=" * 70)
    base_model, base_tok, base_block_size = load_trained_model(dataset_text=dataset_text)
    print(generate(base_model, base_tok, base_block_size, prompt))

    print("\n" + "=" * 70)
    print("SFT MODEL (fine-tuned on the DIRECTOR: instruction dataset)")
    print("=" * 70)
    sft_model, sft_tok, sft_block_size = load_trained_model(
        checkpoint_path=SFT_CHECKPOINT_PATH, dataset_text=dataset_text
    )
    print(generate(sft_model, sft_tok, sft_block_size, prompt))


if __name__ == "__main__":
    main()

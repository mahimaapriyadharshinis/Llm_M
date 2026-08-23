import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
from src.checkpoint import load_trained_model
from src.generate import generate_text
from src.config import DATASET_PATH, DEVICE


def chat_interface():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset_text = f.read()

    print("Loading trained model checkpoint...")
    try:
        model, tokenizer, block_size = load_trained_model(dataset_text=dataset_text)
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("This CLI only serves a trained model. Run 'python src/train.py' first, then try again.")
        return

    # Note: For an LLM to hold a conversation like ChatGPT, it needs Instruction Tuning/RLHF.
    # A base LLM simply auto-completes whatever prompt you write!

    print("\n" + "="*60)
    print("              LLM SHAKESPEARE AUTO-COMPLETE CHAT")
    print("="*60)
    print("Note: This is a base model. It does not answer questions like ChatGPT.")
    print("Instead, it acts like advanced predictive text: you write a prompt,")
    print("and it will complete it in the style of Shakespeare.")
    print("Type 'exit' or 'quit' to close the interface.")
    print("="*60 + "\n")

    while True:
        prompt = input("Enter your Shakespeare prompt (e.g. 'ROMEO:\n'): ")
        if prompt.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break

        if not prompt.strip():
            continue

        print("\nGenerating autocomplete prediction...")

        prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)

        completed_ids = generate_text(
            model=model,
            idx=prompt_ids,
            max_new_tokens=150,
            block_size=block_size,
            strategy="sample",
            temperature=0.8,
            top_k=10,
            top_p=0.9
        )

        completion_text = tokenizer.decode(completed_ids[0].tolist())
        print("-"*40)
        print(completion_text)
        print("-"*40 + "\n")

if __name__ == "__main__":
    chat_interface()

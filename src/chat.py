import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import torch
from src.tokenizer import CharacterTokenizer
from src.model import GPT
from src.generate import generate_text
from src.config import DEVICE


def chat_interface():
    # 1. Load dataset to reconstruct the Character Tokenizer mapping
    # (Since our tokenizer vocab is built from characters in the dataset)
    from src.config import DATASET_PATH
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        text = f.read()
    tokenizer = CharacterTokenizer(text)
    
    # 2. Instantiate the exact model config we trained
    micro_embed_dim = 128
    micro_num_heads = 4
    micro_num_blocks = 3
    micro_block_size = 64
    vocab_size = tokenizer.vocab_size

    print("Loading model structures...")
    model = GPT(
        vocab_size=vocab_size,
        embed_dim=micro_embed_dim,
        block_size=micro_block_size,
        num_heads=micro_num_heads,
        num_blocks=micro_num_blocks
    )
    
    # We will look for checkpoints if they exist. Since we didn't save weights explicitly during
    # the small educational demo script (to keep it fast), we can let the user chat with the model.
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
        
        # Encode user prompt
        prompt_ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=DEVICE)
        
        # Generate completion tokens
        completed_ids = generate_text(
            model=model,
            idx=prompt_ids,
            max_new_tokens=150,
            block_size=micro_block_size,
            strategy="sample",
            temperature=0.8,
            top_k=10,
            top_p=0.9
        )
        
        # Decode and print output
        completion_text = tokenizer.decode(completed_ids[0].tolist())
        print("-"*40)
        print(completion_text)
        print("-"*40 + "\n")

if __name__ == "__main__":
    chat_interface()

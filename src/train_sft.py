"""
Instruction fine-tunes (SFT) a pretrained base checkpoint on the synthetic
"speak as this character" instruction dataset built by dataset_instruction.py.

Loss is masked (-100) on the prompt tokens (model.py's GPT.forward accepts
ignore_index for exactly this) so the model is only trained to predict the
RESPONSE, not to reproduce the instruction it was given -- standard SFT practice.

Requires a pretrained checkpoint to already exist (python src/train.py first);
this script fine-tunes it further rather than training from scratch, and saves
to a separate path so the base checkpoint is never overwritten.
"""
import argparse
import random
import time
from typing import List, Tuple

import torch

from src.checkpoint import DEFAULT_CHECKPOINT_PATH, load_trained_model
from src.config import DATASET_PATH, DEVICE
from src.dataset_instruction import build_instruction_examples, parse_dialogue_blocks
from src.train import get_lr

IGNORE_INDEX = -100
SFT_CHECKPOINT_PATH = "model_checkpoint_sft.pt"


def tokenize_examples(
    examples: List[Tuple[str, str]], tokenizer, block_size: int
) -> List[Tuple[List[int], List[int]]]:
    """
    Tokenizes (prompt, response) pairs into fixed-length (ids, labels) rows of
    length block_size + 1 (so x = ids[:-1], y = labels[1:] both have length
    block_size, matching the rest of this codebase's batching convention).
    Loss is masked (label = IGNORE_INDEX) on prompt tokens and padding.
    """
    target_len = block_size + 1
    rows = []
    for prompt, response in examples:
        prompt_ids = tokenizer.encode(prompt)
        response_ids = tokenizer.encode(response)
        ids = prompt_ids + response_ids
        labels = [IGNORE_INDEX] * len(prompt_ids) + list(response_ids)

        if len(ids) >= target_len:
            # Keep the tail so the response (what we actually train on) survives
            # truncation instead of the prompt.
            ids = ids[-target_len:]
            labels = labels[-target_len:]
        else:
            pad_len = target_len - len(ids)
            ids = ids + [0] * pad_len
            labels = labels + [IGNORE_INDEX] * pad_len

        if all(label == IGNORE_INDEX for label in labels[1:]):
            continue  # nothing left to train on after truncation/masking
        rows.append((ids, labels))
    return rows


def get_sft_batch(rows: List[Tuple[List[int], List[int]]], batch_size: int, device: str) -> tuple:
    batch = random.sample(rows, k=min(batch_size, len(rows)))
    x = torch.tensor([ids[:-1] for ids, _ in batch], dtype=torch.long, device=device)
    y = torch.tensor([labels[1:] for _, labels in batch], dtype=torch.long, device=device)
    return x, y


@torch.no_grad()
def estimate_sft_loss(model, train_rows, val_rows, batch_size, eval_iters=10) -> dict:
    model.eval()
    out = {}
    for split, rows in [("train", train_rows), ("val", val_rows)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_sft_batch(rows, batch_size, DEVICE)
            _, loss, _ = model(x, y, ignore_index=IGNORE_INDEX)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def sft_train(
    base_checkpoint_path: str = DEFAULT_CHECKPOINT_PATH,
    sft_checkpoint_path: str = SFT_CHECKPOINT_PATH,
    max_iters: int = 800,
    eval_interval: int = 100,
    batch_size: int = 16,
    lr: float = 3e-5,  # deliberately much lower than pretraining LR -- fine-tuning, not training from scratch
    verbose: bool = True,
) -> dict:
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset_text = f.read()

    if verbose:
        print(f"Loading base checkpoint from {base_checkpoint_path}...")
    model, tokenizer, block_size = load_trained_model(
        checkpoint_path=base_checkpoint_path, dataset_text=dataset_text
    )

    if verbose:
        print("Building instruction dataset from the Shakespeare corpus...")
    blocks = parse_dialogue_blocks(dataset_text)
    examples = build_instruction_examples(blocks, max_words=min(60, block_size // 2))
    rows = tokenize_examples(examples, tokenizer, block_size)
    random.Random(0).shuffle(rows)
    split_idx = int(len(rows) * 0.9)
    train_rows, val_rows = rows[:split_idx], rows[split_idx:]
    if verbose:
        print(f"{len(rows)} instruction examples tokenized ({len(train_rows)} train / {len(val_rows)} val).")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    model.train()

    train_losses, val_losses, eval_steps = [], [], []
    start_time = time.time()
    for iter_step in range(max_iters + 1):
        cur_lr = get_lr(iter_step, max_steps=max_iters, max_lr=lr, min_lr=lr / 10, warmup_steps=min(50, max_iters // 10))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if iter_step % eval_interval == 0:
            losses = estimate_sft_loss(model, train_rows, val_rows, batch_size)
            train_losses.append(losses["train"])
            val_losses.append(losses["val"])
            eval_steps.append(iter_step)
            if verbose:
                print(f"Step {iter_step:4d} | LR: {cur_lr:.6f} | Train Loss: {losses['train']:.4f} | Val Loss: {losses['val']:.4f}")

        x, y = get_sft_batch(train_rows, batch_size, DEVICE)
        _, loss, _ = model(x, y, ignore_index=IGNORE_INDEX)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

    elapsed = time.time() - start_time

    checkpoint = torch.load(base_checkpoint_path, map_location=DEVICE)
    torch.save({
        **{k: v for k, v in checkpoint.items() if k != "model_state_dict"},
        "model_state_dict": model.state_dict(),
        "sft": True,
    }, sft_checkpoint_path)
    if verbose:
        print(f"\nSFT checkpoint saved to {sft_checkpoint_path}")

    return {
        "max_iters": max_iters, "elapsed_seconds": elapsed,
        "final_train_loss": train_losses[-1], "final_val_loss": val_losses[-1],
        "train_losses": train_losses, "val_losses": val_losses, "eval_steps": eval_steps,
        "num_examples": len(rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Instruction fine-tune a pretrained checkpoint")
    parser.add_argument("--base_checkpoint", type=str, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--out_checkpoint", type=str, default=SFT_CHECKPOINT_PATH)
    parser.add_argument("--iters", type=int, default=800)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    sft_train(
        base_checkpoint_path=args.base_checkpoint, sft_checkpoint_path=args.out_checkpoint,
        max_iters=args.iters, eval_interval=args.eval_interval, batch_size=args.batch_size, lr=args.lr,
    )

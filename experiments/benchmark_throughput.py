"""
Benchmarks training throughput (tokens/sec) with and without torch.autocast mixed
precision, on the actual architecture config from src/config.py. Reports real
measured numbers -- on CPU, bf16 autocast is not guaranteed to help (no tensor
cores to exploit, unlike on a CUDA GPU), so this is measured, not assumed.
"""
import time

import torch

from src.config import BATCH_SIZE, BLOCK_SIZE, DEVICE, EMBED_DIM, NUM_BLOCKS, NUM_HEADS
from src.model import GPT

VOCAB_SIZE = 1000
WARMUP_STEPS = 3
BENCH_STEPS = 15


def run(use_amp: bool) -> tuple:
    torch.manual_seed(0)
    model = GPT(
        vocab_size=VOCAB_SIZE, embed_dim=EMBED_DIM, block_size=BLOCK_SIZE,
        num_heads=NUM_HEADS, num_blocks=NUM_BLOCKS, use_swiglu=True, use_rope=True,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, BLOCK_SIZE), device=DEVICE)
    y = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, BLOCK_SIZE), device=DEVICE)

    def step():
        with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=use_amp):
            _, loss, _ = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for _ in range(WARMUP_STEPS):
        step()

    start = time.time()
    for _ in range(BENCH_STEPS):
        step()
    elapsed = time.time() - start

    tokens_per_step = BATCH_SIZE * BLOCK_SIZE
    total_tokens = tokens_per_step * BENCH_STEPS
    return elapsed, total_tokens / elapsed


def main():
    print(f"Device: {DEVICE} | embed_dim={EMBED_DIM} block_size={BLOCK_SIZE} "
          f"batch_size={BATCH_SIZE} heads={NUM_HEADS} blocks={NUM_BLOCKS}")
    print(f"{WARMUP_STEPS} warmup steps, {BENCH_STEPS} measured steps per configuration.\n")

    fp32_time, fp32_tps = run(use_amp=False)
    print(f"fp32 (baseline):        {fp32_time:6.2f}s  |  {fp32_tps:8.1f} tokens/sec")

    amp_time, amp_tps = run(use_amp=True)
    print(f"autocast bf16:          {amp_time:6.2f}s  |  {amp_tps:8.1f} tokens/sec")

    speedup = fp32_time / amp_time
    print(f"\nSpeedup from autocast: {speedup:.2f}x "
          f"({'faster' if speedup > 1 else 'slower'} than fp32 on this device)")


if __name__ == "__main__":
    main()

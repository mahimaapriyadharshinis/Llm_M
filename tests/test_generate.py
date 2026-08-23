import unittest

import torch

from src.generate import generate_text
from src.model import GPT


class TestGenerate(unittest.TestCase):
    def setUp(self):
        self.vocab_size = 20
        self.block_size = 16
        self.model = GPT(
            vocab_size=self.vocab_size,
            embed_dim=16,
            block_size=self.block_size,
            num_heads=2,
            num_blocks=2,
            use_swiglu=True,
            use_rope=True,
        )
        self.prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)

    def test_greedy_is_deterministic_and_correct_length(self):
        out1 = generate_text(self.model, self.prompt, max_new_tokens=10, block_size=self.block_size, strategy="greedy")
        out2 = generate_text(self.model, self.prompt, max_new_tokens=10, block_size=self.block_size, strategy="greedy")
        self.assertEqual(out1.shape[1], self.prompt.shape[1] + 10)
        self.assertTrue(torch.equal(out1, out2))

    def test_sampled_token_ids_are_within_vocab(self):
        out = generate_text(
            self.model, self.prompt, max_new_tokens=10, block_size=self.block_size,
            strategy="sample", temperature=0.8, top_k=5, top_p=0.9,
        )
        self.assertTrue(torch.all(out >= 0))
        self.assertTrue(torch.all(out < self.vocab_size))

    def test_generation_without_kv_cache_matches_with_cache(self):
        torch.manual_seed(0)
        out_cached = generate_text(self.model, self.prompt, max_new_tokens=8, block_size=self.block_size, strategy="greedy", use_cache=True)
        out_uncached = generate_text(self.model, self.prompt, max_new_tokens=8, block_size=self.block_size, strategy="greedy", use_cache=False)
        self.assertTrue(torch.equal(out_cached, out_uncached))


if __name__ == "__main__":
    unittest.main()

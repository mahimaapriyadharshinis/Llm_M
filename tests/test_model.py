import unittest

import torch

from src.layers import FeedForward, LayerNorm, RMSNorm, SwiGLUFeedForward, TransformerBlock
from src.model import GPT


class TestGPTArchitecture(unittest.TestCase):
    def test_layer_norm(self):
        x = torch.randn(2, 4, 8)
        ln = LayerNorm(8)
        out = ln(x)
        # Check standard normal features along last dimension
        self.assertTrue(torch.allclose(out.mean(-1), torch.zeros(2, 4), atol=1e-5))
        self.assertEqual(out.shape, x.shape)

    def test_rms_norm(self):
        x = torch.randn(2, 4, 8)
        rms = RMSNorm(8)
        out = rms(x)
        self.assertEqual(out.shape, x.shape)

    def test_swiglu_feed_forward(self):
        x = torch.randn(2, 4, 16)
        swiglu = SwiGLUFeedForward(16)
        out = swiglu(x)
        self.assertEqual(out.shape, x.shape)

    def test_feed_forward(self):
        x = torch.randn(2, 4, 16)
        ff = FeedForward(16)
        out = ff(x)
        self.assertEqual(out.shape, x.shape)

    def test_transformer_block(self):
        x = torch.randn(2, 4, 16)
        block = TransformerBlock(embed_dim=16, num_heads=2, use_swiglu=True)
        out, cache = block(x)
        self.assertEqual(out.shape, x.shape)

    def test_gpt_model_forward_and_loss(self):
        vocab_size = 30
        embed_dim = 32
        block_size = 16
        num_heads = 2
        num_blocks = 2
        
        gpt = GPT(vocab_size, embed_dim, block_size, num_heads, num_blocks, use_swiglu=True, use_rope=True)
        
        # Make random input sequence of IDs
        idx = torch.randint(0, vocab_size, (2, 8)) # (Batch Size=2, Seq Len=8)
        targets = torch.randint(0, vocab_size, (2, 8))
        
        # 1. Forward call without targets
        logits, loss, kv_caches = gpt(idx)
        self.assertIsNone(loss)
        self.assertEqual(logits.shape, (2, 8, vocab_size))
        self.assertEqual(len(kv_caches), num_blocks)
        
        # 2. Forward call with targets (computes loss)
        logits, loss, kv_caches = gpt(idx, targets)
        self.assertIsNotNone(loss)
        self.assertEqual(loss.shape, ()) # Scalar loss tensor

if __name__ == "__main__":
    unittest.main()


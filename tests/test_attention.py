import unittest
import torch
from src.attention import CausalSelfAttention, MultiHeadAttention

class TestAttention(unittest.TestCase):
    def test_single_head_attention_shapes(self):
        batch_size = 4
        seq_len = 16
        embed_dim = 64
        
        x = torch.randn(batch_size, seq_len, embed_dim)
        
        # Test Causal Single-Head Attention
        attention_module = CausalSelfAttention(embed_dim)
        out = attention_module(x)
        
        # Output shape should match input shape
        self.assertEqual(out.shape, (batch_size, seq_len, embed_dim))

    def test_multi_head_attention_shapes(self):
        batch_size = 4
        seq_len = 16
        embed_dim = 64
        num_heads = 4
        
        x = torch.randn(batch_size, seq_len, embed_dim)
        
        # Test Multi-Head Causal Attention
        attention_module = MultiHeadAttention(embed_dim, num_heads)
        out, cache = attention_module(x)
        
        # Output shape should match input shape
        self.assertEqual(out.shape, (batch_size, seq_len, embed_dim))

    def test_causality_masking(self):
        # Verify that future tokens cannot influence past tokens
        # If we change the second token in the input, the output representation
        # for the first token must NOT change at all.
        embed_dim = 16
        num_heads = 2
        seq_len = 5
        
        mha = MultiHeadAttention(embed_dim, num_heads)
        mha.eval() # Set to evaluation mode to disable dropout
        
        x1 = torch.randn(1, seq_len, embed_dim)
        x2 = x1.clone()
        x2[0, 3, :] += 5.0  # Modify a token at index 3 (4th position)
        
        with torch.no_grad():
            out1, _ = mha(x1)
            out2, _ = mha(x2)
            
        # The outputs for token index 0, 1, 2 should be identical
        # Because index 3 is in the future relative to indices 0, 1, 2.
        self.assertTrue(torch.allclose(out1[0, :3, :], out2[0, :3, :], atol=1e-5))

if __name__ == "__main__":
    unittest.main()


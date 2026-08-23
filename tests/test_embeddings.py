import unittest

import torch

from src.embeddings import JointEmbedding, PositionalEmbedding, TokenEmbedding


class TestEmbeddings(unittest.TestCase):
    def test_embedding_shapes(self):
        vocab_size = 50
        embed_dim = 128
        block_size = 64
        batch_size = 4
        seq_len = 32

        # Create mock inputs (integer tokens)
        x = torch.randint(0, vocab_size, (batch_size, seq_len))

        # 1. Test Token Embeddings
        tok_emb = TokenEmbedding(vocab_size, embed_dim)
        tok_out = tok_emb(x)
        self.assertEqual(tok_out.shape, (batch_size, seq_len, embed_dim))

        # 2. Test Positional Embeddings
        pos_emb = PositionalEmbedding(block_size, embed_dim)
        pos_out = pos_emb(seq_len)
        self.assertEqual(pos_out.shape, (1, seq_len, embed_dim))

        # 3. Test Joint Embeddings
        joint_emb = JointEmbedding(vocab_size, embed_dim, block_size)
        joint_out = joint_emb(x)
        self.assertEqual(joint_out.shape, (batch_size, seq_len, embed_dim))

if __name__ == "__main__":
    unittest.main()

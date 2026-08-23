import os
import shutil
import tempfile
import unittest

import torch

from src.checkpoint import load_trained_model
from src.model import GPT
from src.tokenizer import CharacterTokenizer


class TestCheckpointRoundTrip(unittest.TestCase):
    """
    Trains no model -- just verifies that save -> load reconstructs the *exact* same
    architecture (embed_dim, heads, blocks, and crucially use_rope/use_swiglu) so that
    a reloaded checkpoint produces identical output to the original in-memory model.
    """

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.checkpoint_path = os.path.join(self.tmp_dir, "model_checkpoint.pt")
        self.tokenizer = CharacterTokenizer("hello world")
        self.vocab_size = self.tokenizer.vocab_size
        self.embed_dim = 16
        self.block_size = 8
        self.num_heads = 2
        self.num_blocks = 2

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _train_and_save(self, use_rope: bool, use_swiglu: bool):
        model = GPT(
            vocab_size=self.vocab_size,
            embed_dim=self.embed_dim,
            block_size=self.block_size,
            num_heads=self.num_heads,
            num_blocks=self.num_blocks,
            use_swiglu=use_swiglu,
            use_rope=use_rope,
        )
        model.eval()
        torch.save({
            'model_state_dict': model.state_dict(),
            'vocab_size': self.vocab_size,
            'embed_dim': self.embed_dim,
            'num_heads': self.num_heads,
            'num_blocks': self.num_blocks,
            'block_size': self.block_size,
            'tokenizer_type': 'char',
            'use_swiglu': use_swiglu,
            'use_rope': use_rope,
        }, self.checkpoint_path)
        return model

    def test_reloaded_model_matches_original_output_with_rope(self):
        original = self._train_and_save(use_rope=True, use_swiglu=True)
        reloaded, tokenizer, block_size = load_trained_model(
            checkpoint_path=self.checkpoint_path, dataset_text="hello world"
        )

        idx = torch.randint(0, self.vocab_size, (1, 5))
        with torch.no_grad():
            logits_original, _, _ = original(idx)
            logits_reloaded, _, _ = reloaded(idx)

        self.assertTrue(torch.allclose(logits_original, logits_reloaded, atol=1e-6))

    def test_reloaded_model_matches_original_output_without_rope(self):
        original = self._train_and_save(use_rope=False, use_swiglu=True)
        reloaded, tokenizer, block_size = load_trained_model(
            checkpoint_path=self.checkpoint_path, dataset_text="hello world"
        )

        idx = torch.randint(0, self.vocab_size, (1, 5))
        with torch.no_grad():
            logits_original, _, _ = original(idx)
            logits_reloaded, _, _ = reloaded(idx)

        self.assertTrue(torch.allclose(logits_original, logits_reloaded, atol=1e-6))

    def test_missing_checkpoint_raises_file_not_found(self):
        missing_path = os.path.join(self.tmp_dir, "does_not_exist.pt")
        with self.assertRaises(FileNotFoundError):
            load_trained_model(checkpoint_path=missing_path, dataset_text="hello world")


if __name__ == "__main__":
    unittest.main()

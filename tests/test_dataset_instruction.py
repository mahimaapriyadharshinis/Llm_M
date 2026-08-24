import unittest

import torch

from src.dataset_instruction import build_instruction_examples, parse_dialogue_blocks
from src.model import GPT


class TestDatasetInstruction(unittest.TestCase):
    def setUp(self):
        self.sample_text = (
            "First Citizen:\n"
            "Before we proceed any further, hear me speak.\n"
            "\n"
            "All:\n"
            "Speak, speak.\n"
            "\n"
            "First Citizen:\n"
            "You are all resolved rather to die than to famish?\n"
            "Is't a verdict?\n"
        )

    def test_parse_dialogue_blocks(self):
        blocks = parse_dialogue_blocks(self.sample_text)
        self.assertEqual(len(blocks), 3)
        self.assertEqual(blocks[0], ("First Citizen", "Before we proceed any further, hear me speak."))
        self.assertEqual(blocks[1], ("All", "Speak, speak."))
        # multi-line speaker turns get joined into one dialogue string
        self.assertEqual(blocks[2], ("First Citizen", "You are all resolved rather to die than to famish? Is't a verdict?"))

    def test_parse_ignores_non_speaker_lines(self):
        text = "This is just a stray line.\n\nAnother one without a colon\n"
        blocks = parse_dialogue_blocks(text)
        self.assertEqual(blocks, [])

    def test_build_instruction_examples_format(self):
        blocks = parse_dialogue_blocks(self.sample_text)
        examples = build_instruction_examples(blocks, min_words=1)
        self.assertGreater(len(examples), 0)
        for prompt, response in examples:
            self.assertIn("DIRECTOR:\nSpeak as ", prompt)
            self.assertTrue(prompt.endswith(".\n\n"))
            # response must be addressed by the same speaker named in the prompt
            speaker = prompt.split("Speak as ", 1)[1].rstrip(".\n\n")
            self.assertTrue(response.startswith(f"{speaker}:\n"))
            self.assertTrue(response.endswith("\n\n"))

    def test_build_instruction_examples_respects_word_length_filters(self):
        blocks = [("SPEAKER", "hi"), ("SPEAKER", "a reasonably normal length line of dialogue here")]
        examples = build_instruction_examples(blocks, min_words=3, max_words=10)
        # "hi" (1 word) should be filtered out, the 9-word line should survive
        self.assertEqual(len(examples), 1)


class TestMaskedLoss(unittest.TestCase):
    def test_ignore_index_excludes_masked_positions_from_loss(self):
        """
        SFT masks loss on prompt tokens via ignore_index=-100. Verify that two
        target tensors differing ONLY at one position produce different losses
        when that position is unmasked, but identical losses once it's masked --
        i.e. the mask actually removes that position's contribution.
        """
        torch.manual_seed(0)
        vocab_size, block_size = 20, 8
        model = GPT(vocab_size=vocab_size, embed_dim=16, block_size=block_size, num_heads=2, num_blocks=2, use_swiglu=True, use_rope=True)
        model.eval()

        idx = torch.randint(0, vocab_size, (1, block_size))
        targets_a = torch.randint(0, vocab_size, (1, block_size))
        targets_b = targets_a.clone()
        targets_b[0, 0] = (targets_a[0, 0] + 1) % vocab_size  # only position 0 differs

        with torch.no_grad():
            # Unmasked: differing position 0 should change the loss
            _, loss_a, _ = model(idx, targets_a)
            _, loss_b, _ = model(idx, targets_b)
            self.assertNotAlmostEqual(loss_a.item(), loss_b.item(), places=6)

            # Masked at position 0: the same pre-mask difference no longer matters
            targets_a_masked = targets_a.clone()
            targets_a_masked[0, 0] = -100
            targets_b_masked = targets_b.clone()
            targets_b_masked[0, 0] = -100
            _, loss_a_masked, _ = model(idx, targets_a_masked, ignore_index=-100)
            _, loss_b_masked, _ = model(idx, targets_b_masked, ignore_index=-100)
            self.assertAlmostEqual(loss_a_masked.item(), loss_b_masked.item(), places=6)


if __name__ == "__main__":
    unittest.main()

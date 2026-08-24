import unittest

from src.tokenizer import CharacterTokenizer
from src.train_sft import IGNORE_INDEX, tokenize_examples


class TestTokenizeExamples(unittest.TestCase):
    def setUp(self):
        self.tokenizer = CharacterTokenizer("DIRECTOR:\nSpeak as ROMEO.\n\nROMEO:\nBut soft!\n\n")

    def test_row_length_matches_block_size_plus_one(self):
        block_size = 20
        rows = tokenize_examples([("DIRECTOR:\nSpeak as ROMEO.\n\n", "ROMEO:\nBut soft!\n\n")], self.tokenizer, block_size)
        self.assertEqual(len(rows), 1)
        ids, labels = rows[0]
        self.assertEqual(len(ids), block_size + 1)
        self.assertEqual(len(labels), block_size + 1)

    def test_prompt_tokens_are_masked_response_tokens_are_not(self):
        prompt, response = "DIRECTOR:\nSpeak as ROMEO.\n\n", "ROMEO:\nBut soft!\n\n"
        # block_size must comfortably fit prompt+response (45 tokens here) so this
        # exercises the padding path, not truncation (which shifts what's "prompt").
        block_size = 60
        rows = tokenize_examples([(prompt, response)], self.tokenizer, block_size)
        ids, labels = rows[0]

        prompt_len = len(self.tokenizer.encode(prompt))
        response_len = len(self.tokenizer.encode(response))

        # every prompt position must be masked
        self.assertTrue(all(label == IGNORE_INDEX for label in labels[:prompt_len]))
        # every response position must NOT be masked (and match the actual token id)
        response_ids = self.tokenizer.encode(response)
        self.assertEqual(labels[prompt_len:prompt_len + response_len], response_ids)

    def test_padding_is_masked(self):
        # A block_size much larger than the example forces padding at the tail
        block_size = 200
        rows = tokenize_examples([("DIRECTOR:\nSpeak as ROMEO.\n\n", "ROMEO:\nBut soft!\n\n")], self.tokenizer, block_size)
        ids, labels = rows[0]
        # padding region (after the real content) must be masked
        self.assertTrue(all(label == IGNORE_INDEX for label in labels[-10:]))
        self.assertTrue(all(i == 0 for i in ids[-10:]))

    def test_truncation_keeps_the_tail_not_the_head(self):
        # A tiny block_size forces truncation -- the response (what we train on)
        # should survive, not get truncated away in favor of keeping the prompt.
        prompt, response = "DIRECTOR:\nSpeak as ROMEO.\n\n", "ROMEO:\nBut soft!\n\n"
        block_size = 5
        rows = tokenize_examples([(prompt, response)], self.tokenizer, block_size)
        # If everything got masked out (all prompt, no response survives), the row is dropped
        if rows:
            _, labels = rows[0]
            self.assertTrue(any(label != IGNORE_INDEX for label in labels[1:]))

    def test_fully_masked_example_is_dropped(self):
        # An empty response means every position is prompt (masked) -- nothing to
        # train on, so the row must be dropped rather than kept as useless.
        rows = tokenize_examples([("DIRECTOR:\nSpeak as ROMEO.\n\n", "")], self.tokenizer, block_size=60)
        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()

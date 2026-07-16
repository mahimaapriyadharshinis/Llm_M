import unittest
from src.tokenizer import CharacterTokenizer, WordTokenizer, SimpleBPETokenizer, pad_and_mask_sequences

class TestTokenizers(unittest.TestCase):
    def setUp(self):
        self.sample_text = "hello world! hello python."

    def test_character_tokenizer(self):
        tokenizer = CharacterTokenizer(self.sample_text)
        # Verify bidirectional correctness
        encoded = tokenizer.encode(self.sample_text)
        decoded = tokenizer.decode(encoded)
        self.assertEqual(decoded, self.sample_text)
        # Verify vocabulary shape
        self.assertEqual(len(tokenizer.stoi), tokenizer.vocab_size)

    def test_word_tokenizer(self):
        tokenizer = WordTokenizer(self.sample_text)
        encoded = tokenizer.encode(self.sample_text)
        decoded = tokenizer.decode(encoded)
        # Words split by punctuation should contain the words
        self.assertIn("hello", tokenizer.stoi)
        self.assertIn("python", tokenizer.stoi)

    def test_bpe_tokenizer(self):
        tokenizer = SimpleBPETokenizer(self.sample_text, target_vocab_size=50)
        encoded = tokenizer.encode(self.sample_text)
        decoded = tokenizer.decode(encoded)
        # Verify decoding output matches stripped input text spacing
        self.assertEqual(decoded.replace(" .", "."), self.sample_text.replace(" .", "."))

    def test_padding_and_masking(self):
        seqs = [[1, 2], [3, 4, 5, 6]]
        padded, masks = pad_and_mask_sequences(seqs, max_len=3, pad_id=0)
        # First seq should be padded: [1, 2, 0]
        self.assertEqual(padded[0], [1, 2, 0])
        self.assertEqual(masks[0], [1, 1, 0])
        # Second seq should be truncated: [3, 4, 5]
        self.assertEqual(padded[1], [3, 4, 5])
        self.assertEqual(masks[1], [1, 1, 1])

if __name__ == "__main__":
    unittest.main()

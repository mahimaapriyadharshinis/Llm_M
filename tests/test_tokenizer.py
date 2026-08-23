import unittest

from src.tokenizer import CharacterTokenizer, SimpleBPETokenizer, WordTokenizer, pad_and_mask_sequences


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
        # Words split by punctuation should round-trip through decode too, not just stoi
        self.assertIn("hello", tokenizer.stoi)
        self.assertIn("python", tokenizer.stoi)
        self.assertIn("hello", decoded)
        self.assertIn("python", decoded)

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

    def test_character_tokenizer_empty_string(self):
        tokenizer = CharacterTokenizer(self.sample_text)
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

    def test_character_tokenizer_unicode(self):
        text = "héllo wörld — café"
        tokenizer = CharacterTokenizer(text)
        encoded = tokenizer.encode(text)
        self.assertEqual(tokenizer.decode(encoded), text)

    def test_character_tokenizer_unseen_char_maps_to_unk(self):
        tokenizer = CharacterTokenizer(self.sample_text)
        # 'z' never appears in sample_text, so it must fall back to <UNK> rather than crash
        encoded = tokenizer.encode("z")
        self.assertEqual(encoded, [tokenizer.stoi[tokenizer.UNK]])

    def test_bpe_tokenizer_empty_string(self):
        tokenizer = SimpleBPETokenizer(self.sample_text, target_vocab_size=50)
        self.assertEqual(tokenizer.encode(""), [])
        self.assertEqual(tokenizer.decode([]), "")

    def test_bpe_tokenizer_unseen_word_does_not_crash(self):
        tokenizer = SimpleBPETokenizer(self.sample_text, target_vocab_size=50)
        # "xyzzy" never appeared during training; encoding must degrade gracefully
        # (fall back to characters/<UNK>) instead of raising.
        encoded = tokenizer.encode("xyzzy")
        self.assertTrue(len(encoded) > 0)
        for token_id in encoded:
            self.assertIn(token_id, tokenizer.itos)

if __name__ == "__main__":
    unittest.main()

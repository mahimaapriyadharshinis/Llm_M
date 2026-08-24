import re
from typing import Dict, List

# =====================================================================
# THEORY OF TOKENIZATION (FOR BEGINNERS)
# =====================================================================
# A Tokenizer is a translator between human text and numbers.
# 
# 1. Character Tokenizer:
#    - Treats each individual letter/symbol as a token.
#    - Pros: Small vocabulary size, no out-of-vocabulary (<UNK>) tokens.
#    - Cons: Long sequences (harder for the model to remember distant context).
#
# 2. Word Tokenizer:
#    - Splits text on whitespace or punctuation into individual words.
#    - Pros: Shorter sequences.
#    - Cons: Very large vocabulary; cannot handle new words (out-of-vocabulary).
#
# 3. Subword Tokenizer (e.g., BPE - Byte Pair Encoding):
#    - The modern standard. It starts with characters and iteratively
#      merges the most frequent pairs of tokens to form subwords.
#    - Pros: Balances vocabulary size and sequence length. Handles unseen words.
# =====================================================================

class CharacterTokenizer:
    """
    Translates text into individual characters and maps them to integer IDs.
    """
    def __init__(self, text: str):
        # Establish unique characters sorted consistently
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars) + 4  # Reserve 4 spots for special tokens
        
        # Define Special Tokens
        self.PAD = "<PAD>"  # ID: 0 (Padding)
        self.UNK = "<UNK>"  # ID: 1 (Unknown)
        self.BOS = "<BOS>"  # ID: 2 (Beginning of Sentence)
        self.EOS = "<EOS>"  # ID: 3 (End of Sentence)
        
        self.special_tokens = [self.PAD, self.UNK, self.BOS, self.EOS]
        
        # Mappings
        self.stoi = {char: idx + 4 for idx, char in enumerate(self.chars)}
        for idx, spec in enumerate(self.special_tokens):
            self.stoi[spec] = idx
            
        self.itos = {idx: char for char, idx in self.stoi.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = []
        if add_special_tokens:
            ids.append(self.stoi[self.BOS])
        
        for char in text:
            ids.append(self.stoi.get(char, self.stoi[self.UNK]))
            
        if add_special_tokens:
            ids.append(self.stoi[self.EOS])
        return ids

    def decode(self, ids: List[int]) -> str:
        # Ignore special tokens during human-readable reconstruction
        return "".join([self.itos.get(idx, "<UNK>") for idx in ids if idx >= 4])


class WordTokenizer:
    """
    Splits text into words, newlines, and punctuation tokens while preserving poem formatting.
    """
    def __init__(self, text: str):
        # Split by words, newlines, or non-alphanumeric punctuation
        tokens = re.findall(r"\n|\w+|[^\w\s]", text, re.UNICODE)
        self.unique_tokens = sorted(list(set(tokens)))
        self.vocab_size = len(self.unique_tokens) + 4
        
        self.PAD = "<PAD>"
        self.UNK = "<UNK>"
        self.BOS = "<BOS>"
        self.EOS = "<EOS>"
        
        self.stoi = {token: idx + 4 for idx, token in enumerate(self.unique_tokens)}
        for idx, spec in enumerate([self.PAD, self.UNK, self.BOS, self.EOS]):
            self.stoi[spec] = idx
            
        self.itos = {idx: token for token, idx in self.stoi.items()}

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        tokens = re.findall(r"\n|\w+|[^\w\s]", text, re.UNICODE)
        ids = []
        if add_special_tokens:
            ids.append(self.stoi[self.BOS])
        
        for tok in tokens:
            ids.append(self.stoi.get(tok, self.stoi[self.UNK]))
            
        if add_special_tokens:
            ids.append(self.stoi[self.EOS])
        return ids

    def decode(self, ids: List[int]) -> str:
        decoded_tokens = []
        for idx in ids:
            if idx < 4:
                continue
            decoded_tokens.append(self.itos.get(idx, ""))
        
        # Cleanly assemble words, newlines, and punctuation without awkward spaces
        text = ""
        for i, token in enumerate(decoded_tokens):
            if token == "\n":
                text += "\n"
            elif token in [",", ".", ";", ":", "!", "?", "'", "-"]:
                text = text.rstrip(" ") + token
            else:
                if text.endswith("\n") or text == "":
                    text += token
                else:
                    text += " " + token
        return text



class SimpleBPETokenizer:
    """
    A simplified Byte Pair Encoding (BPE) tokenizer implemented from scratch.
    It builds a vocabulary of subword units by merging frequent pairs of characters.
    """
    def __init__(self, text: str, target_vocab_size: int = 150):
        # 1. Start with characters
        self.base_chars = sorted(list(set(text)))
        self.PAD, self.UNK, self.BOS, self.EOS = "<PAD>", "<UNK>", "<BOS>", "<EOS>"
        self.stoi = {char: idx + 4 for idx, char in enumerate(self.base_chars)}
        for idx, spec in enumerate([self.PAD, self.UNK, self.BOS, self.EOS]):
            self.stoi[spec] = idx

        self.itos = {idx: char for char, idx in self.stoi.items()}
        
        # We represent text as a list of words, where each word is a list of characters
        # E.g. "hug" -> ['h', 'u', 'g']
        words = text.split()
        word_freqs: Dict[str, int] = {}
        for word in words:
            word_freqs[word] = word_freqs.get(word, 0) + 1
            
        # Structure splits: 'hug' -> ('h', 'u', 'g', '</w>')
        splits = {word: [char for char in word] + ["</w>"] for word in word_freqs}
        
        # Let's add the subword terminator to the vocabulary
        self.stoi["</w>"] = len(self.stoi)
        self.itos[len(self.stoi)-1] = "</w>"
        
        # Learn merges
        num_merges = target_vocab_size - len(self.stoi)
        self.merges = {}  # Map of (token1, token2) -> merged_token

        for _ in range(num_merges):
            pairs: Dict[tuple, int] = {}
            for word, split in splits.items():
                freq = word_freqs[word]
                for i in range(len(split) - 1):
                    pair = (split[i], split[i+1])
                    pairs[pair] = pairs.get(pair, 0) + freq

            if not pairs:
                break

            # Find the most frequent pair
            best_pair = max(pairs, key=lambda p: pairs[p])
            merged_token = "".join(best_pair)
            
            # Update vocabulary mapping
            new_id = len(self.stoi)
            self.stoi[merged_token] = new_id
            self.itos[new_id] = merged_token
            self.merges[best_pair] = merged_token
            
            # Apply merge to splits
            for word in splits:
                split = splits[word]
                i = 0
                new_split = []
                while i < len(split):
                    if i < len(split) - 1 and (split[i], split[i+1]) == best_pair:
                        new_split.append(merged_token)
                        i += 2
                    else:
                        new_split.append(split[i])
                        i += 1
                splits[word] = new_split
                
        self.vocab_size = len(self.stoi)

    def encode(self, text: str) -> List[int]:
        # Simple subword segmentation using learned merges
        words = text.split()
        encoded_ids = []
        for word in words:
            split = [char for char in word] + ["</w>"]
            
            # Iteratively apply merges in the order they were learned
            for pair, merged in self.merges.items():
                i = 0
                new_split = []
                while i < len(split):
                    if i < len(split) - 1 and (split[i], split[i+1]) == pair:
                        new_split.append(merged)
                        i += 2
                    else:
                        new_split.append(split[i])
                        i += 1
                split = new_split
                
            for token in split:
                encoded_ids.append(self.stoi.get(token, self.stoi[self.UNK]))
        return encoded_ids

    def decode(self, ids: List[int]) -> str:
        tokens = [self.itos.get(idx, "<UNK>") for idx in ids if idx >= 4]
        # Merge BPE token string representations, replacing </w> with space
        decoded = "".join(tokens).replace("</w>", " ")
        return decoded.strip()


def pad_and_mask_sequences(
    sequences: List[List[int]], 
    max_len: int, 
    pad_id: int
) -> tuple:
    """
    Pads or truncates sequences to max_len, and generates attention masks.
    
    Attention Mask:
    - 1 for real tokens that the model should read.
    - 0 for <PAD> tokens that the model should ignore.
    """
    padded_seqs = []
    attention_masks = []
    
    for seq in sequences:
        if len(seq) > max_len:
            # Truncate
            padded = seq[:max_len]
            mask = [1] * max_len
        else:
            # Pad
            padding_needed = max_len - len(seq)
            padded = seq + [pad_id] * padding_needed
            mask = [1] * len(seq) + [0] * padding_needed
            
        padded_seqs.append(padded)
        attention_masks.append(mask)
        
    return padded_seqs, attention_masks


if __name__ == "__main__":
    test_text = "To be, or not to be, that is the question."
    print("Source Text: ", test_text)
    
    # 1. Character Tokenizer Test
    char_tok = CharacterTokenizer(test_text)
    char_encoded = char_tok.encode(test_text)
    print("\n[Character Tokenizer]")
    print("Encoded IDs (first 10):", char_encoded[:10])
    print("Decoded text:", char_tok.decode(char_encoded))
    
    # 2. Word Tokenizer Test
    word_tok = WordTokenizer(test_text)
    word_encoded = word_tok.encode(test_text)
    print("\n[Word Tokenizer]")
    print("Encoded IDs:", word_encoded)
    print("Decoded text:", word_tok.decode(word_encoded))

    # 3. BPE Tokenizer Test
    bpe_tok = SimpleBPETokenizer(test_text, target_vocab_size=60)
    bpe_encoded = bpe_tok.encode(test_text)
    print("\n[BPE Tokenizer]")
    print("Encoded IDs:", bpe_encoded)
    print("Decoded text:", bpe_tok.decode(bpe_encoded))

    # Padding and Masking Test
    print("\n[Padding & Masking Test]")
    seqs = [[5, 6, 7], [10, 11, 12, 13, 14]]
    padded, masks = pad_and_mask_sequences(seqs, max_len=4, pad_id=0)
    print("Padded output:", padded)
    print("Attention masks:", masks)

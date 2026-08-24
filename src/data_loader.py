import os
from typing import Any, Dict, Tuple

import requests

from src.config import DATASET_PATH, DATASET_URL


def download_dataset() -> None:
    """
    Downloads the Tiny Shakespeare dataset if it doesn't already exist locally.
    """
    if os.path.exists(DATASET_PATH):
        print(f"Dataset already exists at: {DATASET_PATH}")
        return

    print(f"Downloading dataset from {DATASET_URL}...")
    os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
    
    response = requests.get(DATASET_URL)
    response.raise_for_status()  # Check for errors during download
    
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        f.write(response.text)
    
    print(f"Dataset successfully saved to: {DATASET_PATH}")

def analyze_dataset() -> Dict[str, Any]:
    """
    Loads the raw text, computes basic vocabulary and text statistics,
    and returns a summary dictionary.
    """
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset file not found at {DATASET_PATH}. Run download_dataset() first.")

    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    total_chars = len(text)
    unique_chars = sorted(list(set(text)))
    vocab_size = len(unique_chars)

    # Let's count some character distributions to understand vocabulary frequency
    char_freq: Dict[str, int] = {}
    for char in text[:10000]:  # Scan first 10,000 characters for a quick sample distribution
        char_freq[char] = char_freq.get(char, 0) + 1

    return {
        "text_sample": text[:250],
        "total_characters": total_chars,
        "vocabulary_size": vocab_size,
        "unique_characters": unique_chars,
        "sample_char_frequencies": dict(sorted(char_freq.items(), key=lambda x: x[1], reverse=True)[:5])
    }

def split_dataset(train_ratio: float = 0.9) -> Tuple[str, str]:
    """
    Splits the dataset into training and validation strings.
    We split sequentially rather than randomly because sequence order
    is important in text data (maintaining context).
    
    Args:
        train_ratio: The fraction of text allocated to the training set (default: 90%)
    
    Returns:
        Tuple[str, str]: (train_data, val_data)
    """
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        text = f.read()

    split_idx = int(len(text) * train_ratio)
    train_data = text[:split_idx]
    val_data = text[split_idx:]
    
    return train_data, val_data

if __name__ == "__main__":
    # Test file execution
    download_dataset()
    stats = analyze_dataset()
    print("\n--- Dataset Statistics ---")
    print(f"Total Characters: {stats['total_characters']}")
    print(f"Vocabulary Size: {stats['vocabulary_size']}")
    print("Unique characters: ", repr("".join(stats['unique_characters'][:20])) + " ...")
    
    train_text, val_text = split_dataset()
    print(f"Train set size: {len(train_text)} characters")
    print(f"Val set size: {len(val_text)} characters")

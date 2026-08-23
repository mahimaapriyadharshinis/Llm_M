import torch

from src.config import BATCH_SIZE, BLOCK_SIZE, DEVICE
from src.data_loader import split_dataset


class MiniBatchDataLoader:
    """
    Handles extracting random mini-batches of inputs (x) and targets (y)
    from our training or validation text sequences.
    """
    def __init__(self, tokenizer, is_train: bool = True):
        # 1. Load dataset split
        train_text, val_text = split_dataset(train_ratio=0.9)
        text = train_text if is_train else val_text
        
        # 2. Encode whole text into IDs once to save compute
        encoded = tokenizer.encode(text)
        self.data = torch.tensor(encoded, dtype=torch.long)
        
    def get_batch(self, batch_size: int = BATCH_SIZE, block_size: int = BLOCK_SIZE) -> tuple:
        """
        Retrieves a random batch of inputs (x) and targets (y).
        """
        # Generate random starting offsets
        ix = torch.randint(len(self.data) - block_size, (batch_size,))
        
        x = torch.stack([self.data[i:i+block_size] for i in ix]).to(DEVICE)
        y = torch.stack([self.data[i+1:i+block_size+1] for i in ix]).to(DEVICE)
        
        return x, y



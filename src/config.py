import os

# Data Paths
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
DATASET_PATH = os.path.join(DATA_DIR, "input.txt")
DATASET_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

# Model Hyperparameters (actually used by src/train.py -- change values here, not there)
BATCH_SIZE = 32        # How many independent sequences we process in parallel
BLOCK_SIZE = 128       # Maximum context length (number of tokens the model looks at)
EMBED_DIM = 192        # Dimension of embedding vectors
NUM_HEADS = 6          # Number of attention heads
NUM_BLOCKS = 4         # Number of stacked Transformer blocks
DROPOUT = 0.2          # Fraction of activations to randomly set to zero for regularization
LEARNING_RATE = 3e-4   # Step size for optimization
MAX_ITERS = 5000       # Total training iterations
EVAL_INTERVAL = 200    # Evaluate performance every N steps
EVAL_ITERS = 5         # Low evaluation iterations for ultra-fast CPU progress
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"




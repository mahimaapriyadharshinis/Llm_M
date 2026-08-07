import os

# Data Paths
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data"))
DATASET_PATH = os.path.join(DATA_DIR, "input.txt")
DATASET_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

# Model Hyperparameters (Placeholder for future phases, but defined here for structure)
BATCH_SIZE = 64        # How many independent sequences we process in parallel
BLOCK_SIZE = 256       # Maximum context length (number of tokens the model looks at)
EMBED_DIM = 384        # Dimension of embedding vectors
NUM_HEADS = 6          # Number of attention heads
NUM_BLOCKS = 6         # Number of stacked Transformer blocks
DROPOUT = 0.2          # Fraction of activations to randomly set to zero for regularization
LEARNING_RATE = 3e-4   # Step size for optimization
MAX_ITERS = 5000       # Total training iterations
EVAL_INTERVAL = 100    # Evaluate performance every N steps
EVAL_ITERS = 20        # Number of batches to average loss over during evaluation (20 batches for fast CPU training)
DEVICE = "cpu"         # Run on CPU for this local educational environment


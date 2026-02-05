"""
Configuration and environment setup for AdaptiveRAG.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"

# Model configurations
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384  # MiniLM-L6-v2 dimension
SPACY_MODEL = "en_core_web_lg"

# Retrieval settings
VECTOR_TOP_K = 10
GRAPH_HOPS = 2
CHUNK_SIZE = 512
CHUNK_OVERLAP = 50

# LLM settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = "gpt-4o-mini"
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 256

# Training settings
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 5

# Router architecture
ROUTER_HIDDEN_DIMS = [256, 64]
NUM_CLASSES = 3  # VECTOR, GRAPH, HYBRID


def validate_config():
    """Validate that required configurations are set."""
    if not OPENAI_API_KEY:
        print("WARNING: OPENAI_API_KEY not set. Add it to .env file.")
        return False
    return True

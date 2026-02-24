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

# SpaCy model (used by router feature extraction)
SPACY_MODEL = "en_core_web_lg"

# Vector embeddings (paper: text-embedding-ada-002)
VECTOR_EMBEDDING_MODEL = os.getenv("VECTOR_EMBEDDING_MODEL", "text-embedding-ada-002")
EMBEDDING_MODEL = VECTOR_EMBEDDING_MODEL
EMBEDDING_DIM = 1536  # text-embedding-ada-002 dimension

# Retrieval settings (matching paper: 256-token chunks, top-10, no reranking)
VECTOR_TOP_K = 10
GRAPH_HOPS = 2
CHUNK_SIZE = 256
# Paper does not mention overlap; use non-overlapping chunks.
CHUNK_OVERLAP = 0

# LLM settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = "gpt-4.1-nano-2025-04-14"
LLM_TEMPERATURE = 0  # Deterministic for reproducible labels
LLM_MAX_TOKENS = 512

# GraphRAG LLM concurrency/retry (speed vs rate-limit safety)
GRAPH_LLM_WORKERS = int(os.getenv("GRAPH_LLM_WORKERS", "4"))
GRAPH_LLM_MAX_RETRIES = int(os.getenv("GRAPH_LLM_MAX_RETRIES", "2"))
GRAPH_LLM_RETRY_BACKOFF = float(os.getenv("GRAPH_LLM_RETRY_BACKOFF", "1.5"))
GRAPH_SUMMARY_WORKERS = int(os.getenv("GRAPH_SUMMARY_WORKERS", "2"))

# Router embeddings (features)
ROUTER_EMBEDDING_MODEL = os.getenv(
    "ROUTER_EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)


# Training settings
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 10

# Router architecture
ROUTER_HIDDEN_DIMS = [64, 32]
NUM_CLASSES = 3  # VECTOR, GRAPH, HYBRID
NUM_CLASSES_BINARY = 2  # VECTOR_SUFFICIENT, GRAPH_NEEDED
BINARY_LABEL_NAMES = ["VECTOR_SUFFICIENT", "GRAPH_NEEDED"]

# Focal Loss settings
FOCAL_LOSS_GAMMA = 2.0

# Multi-seed experiment
DEFAULT_SEEDS = [42, 123, 456, 789, 1024]

# Retrieval feature extraction (10d probe features)
RETRIEVAL_FEATURE_DIM = 10
VEC_CONFIDENCE_THRESHOLD = 0.75
GRAPH_COVERAGE_THRESHOLD = 0.5
VEC_HIGH_CONF_SIM_THRESHOLD = 0.8


def validate_config():
    """Validate that required configurations are set."""
    if not OPENAI_API_KEY:
        print("WARNING: OPENAI_API_KEY not set. Both RAG and GraphRAG require it.")
        return False
    return True

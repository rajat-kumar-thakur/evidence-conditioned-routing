"""
GraphRAG vs Vector RAG - Comparative Research Framework

A research framework for comparing Knowledge Graph-based RAG (GraphRAG)
against traditional Vector Database RAG for multi-hop reasoning tasks.
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from src.common.config import Config
from src.common.logger import get_logger

__all__ = ["Config", "get_logger", "__version__"]

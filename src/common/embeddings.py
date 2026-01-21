"""Embedding model wrappers for vector representations."""

from abc import ABC, abstractmethod
from typing import List, Optional, Literal
import numpy as np

from src.common.logger import get_logger

logger = get_logger(__name__)


class BaseEmbeddingModel(ABC):
    """Abstract base class for embedding models."""

    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of texts.

        Args:
            texts: List of text strings to embed

        Returns:
            NumPy array of shape (len(texts), embedding_dim)
        """
        pass

    @abstractmethod
    def embed_query(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single query text.

        Args:
            text: Query text to embed

        Returns:
            NumPy array of shape (embedding_dim,)
        """
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        pass


class OpenAIEmbeddings(BaseEmbeddingModel):
    """OpenAI embedding model wrapper."""

    DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        batch_size: int = 100,
    ):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.batch_size = batch_size
        self._dimension = self.DIMENSIONS.get(model, 1536)

    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts with batching."""
        all_embeddings = []

        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self.client.embeddings.create(model=self.model, input=batch)
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        return np.array(all_embeddings)

    def embed_query(self, text: str) -> np.ndarray:
        """Generate embedding for a single query."""
        response = self.client.embeddings.create(model=self.model, input=[text])
        return np.array(response.data[0].embedding)

    @property
    def dimension(self) -> int:
        return self._dimension


class SentenceTransformerEmbeddings(BaseEmbeddingModel):
    """Sentence Transformers embedding model wrapper (local, free)."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
    ):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name
        self._dimension = self.model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    def embed_query(self, text: str) -> np.ndarray:
        """Generate embedding for a single query."""
        return self.model.encode(text, convert_to_numpy=True)

    @property
    def dimension(self) -> int:
        return self._dimension


class EmbeddingModel:
    """
    Factory class for creating embedding models.

    Usage:
        # OpenAI embeddings
        model = EmbeddingModel.create("openai", api_key="...")
        embeddings = model.embed(["text1", "text2"])

        # Local sentence-transformers (free)
        model = EmbeddingModel.create("sentence-transformers")
        embeddings = model.embed(["text1", "text2"])
    """

    # Popular sentence-transformer models for different use cases
    RECOMMENDED_MODELS = {
        "fast": "all-MiniLM-L6-v2",  # Fast, good for prototyping
        "accurate": "all-mpnet-base-v2",  # More accurate, slower
        "multilingual": "paraphrase-multilingual-MiniLM-L12-v2",
        "large": "all-roberta-large-v1",  # Highest quality
    }

    @staticmethod
    def create(
        provider: Literal["openai", "sentence-transformers"],
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        **kwargs,
    ) -> BaseEmbeddingModel:
        """
        Create an embedding model instance.

        Args:
            provider: "openai" or "sentence-transformers"
            model_name: Model name (provider-specific)
            api_key: API key (required for OpenAI)
            **kwargs: Additional provider-specific arguments

        Returns:
            Embedding model instance
        """
        if provider == "openai":
            if not api_key:
                raise ValueError("API key required for OpenAI embeddings")
            return OpenAIEmbeddings(
                api_key=api_key,
                model=model_name or "text-embedding-3-small",
                **kwargs,
            )
        elif provider == "sentence-transformers":
            return SentenceTransformerEmbeddings(
                model_name=model_name or "all-MiniLM-L6-v2",
                **kwargs,
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")

    @staticmethod
    def list_recommended_models() -> dict:
        """List recommended sentence-transformer models."""
        return EmbeddingModel.RECOMMENDED_MODELS

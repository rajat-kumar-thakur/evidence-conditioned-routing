"""Vector retriever for the Vector RAG pipeline."""

from typing import List, Tuple, Optional
import numpy as np

from src.common.embeddings import BaseEmbeddingModel
from src.common.data_loader import Chunk
from src.vector_rag.vector_store import VectorStore
from src.common.logger import get_logger

logger = get_logger(__name__)


class VectorRetriever:
    """
    Retriever component for Vector RAG pipeline.

    Handles query embedding and similarity-based retrieval from vector store.
    """

    def __init__(
        self,
        embedding_model: BaseEmbeddingModel,
        vector_store: VectorStore,
        top_k: int = 5,
        similarity_threshold: Optional[float] = None,
    ):
        """
        Initialize the retriever.

        Args:
            embedding_model: Model for generating query embeddings
            vector_store: Vector store containing document embeddings
            top_k: Number of results to retrieve
            similarity_threshold: Minimum similarity score (0-1)
        """
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[Tuple[Chunk, float]]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: The search query
            top_k: Override default top_k
            threshold: Override default similarity threshold

        Returns:
            List of (chunk, similarity_score) tuples sorted by relevance
        """
        k = top_k or self.top_k
        thresh = threshold or self.similarity_threshold

        # Generate query embedding
        query_embedding = self.embedding_model.embed_query(query)

        # Search vector store
        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=k,
            threshold=thresh,
        )

        logger.debug(f"Retrieved {len(results)} chunks for query: {query[:50]}...")
        return results

    def retrieve_with_reranking(
        self,
        query: str,
        initial_k: int = 20,
        final_k: int = 5,
        reranker=None,
    ) -> List[Tuple[Chunk, float]]:
        """
        Two-stage retrieval with reranking.

        First retrieves more candidates, then reranks with a cross-encoder.

        Args:
            query: The search query
            initial_k: Number of initial candidates
            final_k: Number of final results after reranking
            reranker: Optional cross-encoder reranker model

        Returns:
            Reranked list of (chunk, score) tuples
        """
        # Initial retrieval
        candidates = self.retrieve(query, top_k=initial_k)

        if not reranker or len(candidates) <= final_k:
            return candidates[:final_k]

        # Rerank with cross-encoder
        pairs = [(query, chunk.content) for chunk, _ in candidates]
        rerank_scores = reranker.predict(pairs)

        # Sort by rerank scores
        reranked = sorted(
            zip(candidates, rerank_scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [(chunk, float(score)) for (chunk, _), score in reranked[:final_k]]

    def format_context(
        self,
        results: List[Tuple[Chunk, float]],
        max_tokens: Optional[int] = None,
        include_metadata: bool = False,
    ) -> str:
        """
        Format retrieved chunks into a context string for the LLM.

        Args:
            results: Retrieved (chunk, score) tuples
            max_tokens: Optional maximum context length (approximate)
            include_metadata: Whether to include chunk metadata

        Returns:
            Formatted context string
        """
        context_parts = []

        for i, (chunk, score) in enumerate(results, 1):
            if include_metadata:
                source = chunk.metadata.get("source", "Unknown")
                header = f"[Document {i}] (Source: {source}, Relevance: {score:.3f})"
            else:
                header = f"[Document {i}]"

            context_parts.append(f"{header}\n{chunk.content}")

        context = "\n\n".join(context_parts)

        # Rough token limit (assuming ~4 chars per token)
        if max_tokens:
            max_chars = max_tokens * 4
            if len(context) > max_chars:
                context = context[:max_chars] + "\n[Context truncated...]"

        return context

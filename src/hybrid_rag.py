"""
Hybrid RAG implementation that combines Vector and Graph retrieval.
"""
from typing import List, Dict, Any, Tuple

from .config import VECTOR_TOP_K
from .utils import format_context
from .vector_rag import VectorRAG
from .graph_rag import GraphRAG


class HybridRAG:
    """Hybrid Retrieval Augmented Generation system."""

    def __init__(self, vector_rag: VectorRAG, graph_rag: GraphRAG, max_docs: int = 12):
        """
        Initialize Hybrid RAG system.

        Args:
            vector_rag: Initialized VectorRAG instance
            graph_rag: Initialized GraphRAG instance
            max_docs: Maximum number of combined documents
        """
        self.vector_rag = vector_rag
        self.graph_rag = graph_rag
        self.max_docs = max_docs

    def retrieve(
        self,
        query: str,
        vector_top_k: int = VECTOR_TOP_K,
        graph_max_docs: int = 10,
        allow_llm_extraction: bool = True,
        allow_fallback: bool = False
    ) -> Tuple[List[str], float]:
        """
        Retrieve documents from both Vector and Graph RAG and merge.

        Returns:
            Tuple of (combined documents, total retrieval time in ms)
        """
        vector_docs, vector_time = self.vector_rag.retrieve(query, top_k=vector_top_k)
        graph_docs, graph_time = self.graph_rag.retrieve(
            query,
            max_docs=graph_max_docs,
            allow_llm_extraction=allow_llm_extraction,
            allow_fallback=allow_fallback
        )

        # Deduplicate while preserving order
        combined = []
        for doc in vector_docs + graph_docs:
            if doc not in combined:
                combined.append(doc)
            if len(combined) >= self.max_docs:
                break

        return combined, vector_time + graph_time

    def generate_answer(self, query: str, context: str) -> Tuple[str, float]:
        """Generate answer using the VectorRAG LLM client."""
        return self.vector_rag.generate_answer(query, context)

    def query(
        self,
        question: str,
        vector_top_k: int = VECTOR_TOP_K,
        graph_max_docs: int = 10
    ) -> Dict[str, Any]:
        """
        Full Hybrid RAG pipeline: retrieve and generate.
        """
        documents, retrieval_time = self.retrieve(
            question, vector_top_k=vector_top_k, graph_max_docs=graph_max_docs
        )
        context = format_context(documents) if documents else "No context found."
        answer, generation_time = self.generate_answer(question, context)

        return {
            "question": question,
            "answer": answer,
            "retrieved_docs": documents,
            "context": context,
            "timing": {
                "retrieval_ms": retrieval_time,
                "generation_ms": generation_time,
                "total_ms": retrieval_time + generation_time
            }
        }

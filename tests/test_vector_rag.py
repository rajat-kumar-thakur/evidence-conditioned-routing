"""Tests for Vector RAG pipeline."""

import pytest
import numpy as np
from pathlib import Path

from src.common.data_loader import Document, TextChunker, Chunk
from src.vector_rag.vector_store import FAISSStore


class TestTextChunker:
    """Tests for text chunking functionality."""

    def test_fixed_chunking(self):
        """Test basic fixed-size chunking."""
        doc = Document(content="This is a test document. " * 100)
        chunker = TextChunker(chunk_size=100, chunk_overlap=10)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 1
        assert all(isinstance(c, Chunk) for c in chunks)
        assert all(len(c.content) <= 120 for c in chunks)  # Allow some slack

    def test_chunking_preserves_content(self):
        """Test that chunking doesn't lose content."""
        original = "Word " * 50
        doc = Document(content=original)
        chunker = TextChunker(chunk_size=50, chunk_overlap=5)
        chunks = chunker.chunk_document(doc)

        # Reconstruct (approximately)
        reconstructed_words = set()
        for chunk in chunks:
            reconstructed_words.update(chunk.content.split())

        original_words = set(original.split())
        assert original_words == reconstructed_words


class TestFAISSStore:
    """Tests for FAISS vector store."""

    def test_add_and_search(self):
        """Test adding vectors and searching."""
        store = FAISSStore(dimension=4)

        # Create test data
        embeddings = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ], dtype=np.float32)

        chunks = [
            Chunk(content=f"chunk {i}", doc_id="doc1", chunk_id=f"c{i}", start_char=0, end_char=10)
            for i in range(3)
        ]

        store.add(embeddings, chunks)
        assert store.size == 3

        # Search
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = store.search(query, top_k=2)

        assert len(results) == 2
        assert results[0][0].content == "chunk 0"  # Should be most similar

    def test_empty_store(self):
        """Test searching empty store."""
        store = FAISSStore(dimension=4)
        query = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        results = store.search(query, top_k=5)
        assert len(results) == 0


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_f1_calculation(self):
        """Test F1 score calculation."""
        from src.evaluation.metrics import calculate_f1

        # Exact match
        f1, prec, rec = calculate_f1("hello world", "hello world")
        assert f1 == 1.0

        # Partial match
        f1, prec, rec = calculate_f1("hello world foo", "hello world")
        assert 0 < f1 < 1

        # No match
        f1, prec, rec = calculate_f1("abc", "xyz")
        assert f1 == 0.0

    def test_normalize_answer(self):
        """Test answer normalization."""
        from src.evaluation.metrics import normalize_answer

        assert normalize_answer("The Answer") == "answer"
        assert normalize_answer("A cat, a dog!") == "cat dog"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

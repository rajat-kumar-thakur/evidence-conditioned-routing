"""Vector store implementations for document storage and retrieval."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import numpy as np
import json

from src.common.logger import get_logger
from src.common.data_loader import Chunk

logger = get_logger(__name__)


class VectorStore(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    def add(
        self,
        embeddings: np.ndarray,
        chunks: List[Chunk],
        ids: Optional[List[str]] = None,
    ) -> None:
        """Add embeddings and associated chunks to the store."""
        pass

    @abstractmethod
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: Optional[float] = None,
    ) -> List[Tuple[Chunk, float]]:
        """Search for similar chunks. Returns list of (chunk, score) tuples."""
        pass

    @abstractmethod
    def save(self, path: Path) -> None:
        """Save the vector store to disk."""
        pass

    @abstractmethod
    def load(self, path: Path) -> None:
        """Load the vector store from disk."""
        pass

    @property
    @abstractmethod
    def size(self) -> int:
        """Return the number of vectors in the store."""
        pass


class FAISSStore(VectorStore):
    """FAISS-based vector store for efficient similarity search."""

    def __init__(self, dimension: int, index_type: str = "flat"):
        """
        Initialize FAISS store.

        Args:
            dimension: Embedding dimension
            index_type: "flat" (exact) or "ivf" (approximate, faster for large datasets)
        """
        import faiss

        self.dimension = dimension
        self.index_type = index_type

        if index_type == "flat":
            self.index = faiss.IndexFlatIP(dimension)  # Inner product (cosine sim)
        elif index_type == "ivf":
            quantizer = faiss.IndexFlatIP(dimension)
            self.index = faiss.IndexIVFFlat(quantizer, dimension, 100)
        else:
            raise ValueError(f"Unknown index type: {index_type}")

        self.chunks: List[Chunk] = []
        self.id_to_idx: Dict[str, int] = {}

    def add(
        self,
        embeddings: np.ndarray,
        chunks: List[Chunk],
        ids: Optional[List[str]] = None,
    ) -> None:
        """Add embeddings and chunks to the store."""
        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks")

        # Normalize embeddings for cosine similarity
        embeddings = embeddings.astype(np.float32)
        faiss_normalize = __import__("faiss").normalize_L2
        faiss_normalize(embeddings)

        # Train IVF index if needed
        if self.index_type == "ivf" and not self.index.is_trained:
            self.index.train(embeddings)

        # Add to index
        start_idx = len(self.chunks)
        self.index.add(embeddings)

        # Store chunks and mappings
        for i, chunk in enumerate(chunks):
            chunk_id = ids[i] if ids else chunk.chunk_id
            self.id_to_idx[chunk_id] = start_idx + i
            self.chunks.append(chunk)

        logger.info(f"Added {len(chunks)} vectors to FAISS store")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: Optional[float] = None,
    ) -> List[Tuple[Chunk, float]]:
        """Search for similar chunks."""
        import faiss

        # Normalize query
        query = query_embedding.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(query)

        # Search
        scores, indices = self.index.search(query, min(top_k, self.size))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty results
                continue
            if threshold and score < threshold:
                continue
            results.append((self.chunks[idx], float(score)))

        return results

    def save(self, path: Path) -> None:
        """Save index and metadata to disk."""
        import faiss

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        faiss.write_index(self.index, str(path / "index.faiss"))

        # Save chunks and metadata
        metadata = {
            "dimension": self.dimension,
            "index_type": self.index_type,
            "chunks": [
                {
                    "content": c.content,
                    "doc_id": c.doc_id,
                    "chunk_id": c.chunk_id,
                    "start_char": c.start_char,
                    "end_char": c.end_char,
                    "metadata": c.metadata,
                }
                for c in self.chunks
            ],
            "id_to_idx": self.id_to_idx,
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f)

        logger.info(f"Saved FAISS store to {path}")

    def load(self, path: Path) -> None:
        """Load index and metadata from disk."""
        import faiss

        path = Path(path)

        # Load FAISS index
        self.index = faiss.read_index(str(path / "index.faiss"))

        # Load metadata
        with open(path / "metadata.json") as f:
            metadata = json.load(f)

        self.dimension = metadata["dimension"]
        self.index_type = metadata["index_type"]
        self.id_to_idx = metadata["id_to_idx"]
        self.chunks = [
            Chunk(
                content=c["content"],
                doc_id=c["doc_id"],
                chunk_id=c["chunk_id"],
                start_char=c["start_char"],
                end_char=c["end_char"],
                metadata=c["metadata"],
            )
            for c in metadata["chunks"]
        ]

        logger.info(f"Loaded FAISS store from {path} ({self.size} vectors)")

    @property
    def size(self) -> int:
        return self.index.ntotal


class ChromaStore(VectorStore):
    """ChromaDB-based vector store with built-in persistence."""

    def __init__(
        self,
        collection_name: str = "rag_documents",
        persist_directory: Optional[Path] = None,
    ):
        """
        Initialize ChromaDB store.

        Args:
            collection_name: Name of the collection
            persist_directory: Directory for persistent storage
        """
        import chromadb

        if persist_directory:
            self.client = chromadb.PersistentClient(path=str(persist_directory))
        else:
            self.client = chromadb.Client()

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self.collection_name = collection_name
        self._chunks: Dict[str, Chunk] = {}

    def add(
        self,
        embeddings: np.ndarray,
        chunks: List[Chunk],
        ids: Optional[List[str]] = None,
    ) -> None:
        """Add embeddings and chunks to ChromaDB."""
        chunk_ids = ids or [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "start_char": c.start_char,
                "end_char": c.end_char,
                **{k: str(v) for k, v in c.metadata.items()},
            }
            for c in chunks
        ]

        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=documents,
            metadatas=metadatas,
            ids=chunk_ids,
        )

        # Cache chunks for retrieval
        for chunk_id, chunk in zip(chunk_ids, chunks):
            self._chunks[chunk_id] = chunk

        logger.info(f"Added {len(chunks)} vectors to ChromaDB")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: Optional[float] = None,
    ) -> List[Tuple[Chunk, float]]:
        """Search for similar chunks in ChromaDB."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        if results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                # ChromaDB returns distances, convert to similarity
                distance = results["distances"][0][i]
                similarity = 1 - distance  # For cosine distance

                if threshold and similarity < threshold:
                    continue

                # Reconstruct chunk from stored data or cache
                if chunk_id in self._chunks:
                    chunk = self._chunks[chunk_id]
                else:
                    meta = results["metadatas"][0][i]
                    chunk = Chunk(
                        content=results["documents"][0][i],
                        doc_id=meta.get("doc_id", "unknown"),
                        chunk_id=chunk_id,
                        start_char=int(meta.get("start_char", 0)),
                        end_char=int(meta.get("end_char", 0)),
                        metadata=meta,
                    )

                output.append((chunk, similarity))

        return output

    def save(self, path: Path) -> None:
        """ChromaDB with PersistentClient auto-saves."""
        logger.info("ChromaDB auto-persists when using PersistentClient")

    def load(self, path: Path) -> None:
        """Reload collection from persistent storage."""
        self.collection = self.client.get_collection(self.collection_name)
        logger.info(f"Loaded ChromaDB collection: {self.collection_name}")

    @property
    def size(self) -> int:
        return self.collection.count()

"""
Vector RAG Implementation using ChromaDB and Sentence Transformers.
"""
import time
from typing import List, Dict, Any, Optional, Tuple
from sentence_transformers import SentenceTransformer
import chromadb
from openai import OpenAI

from .config import (
    EMBEDDING_MODEL, VECTOR_TOP_K, CHUNK_SIZE, CHUNK_OVERLAP,
    OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    EMBEDDINGS_DIR
)
from .utils import chunk_text, format_context


class VectorRAG:
    """Vector-based Retrieval Augmented Generation system."""

    def __init__(self, collection_name: str = "hotpotqa"):
        """
        Initialize Vector RAG system.

        Args:
            collection_name: Name for the ChromaDB collection
        """
        # Initialize embedding model
        print(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.embedding_model = SentenceTransformer(EMBEDDING_MODEL)

        # Initialize ChromaDB (persistent storage)
        persist_path = str(EMBEDDINGS_DIR / "chroma_db")
        self.chroma_client = chromadb.PersistentClient(path=persist_path)

        # Get or create collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        # Initialize OpenAI client
        self.llm_client = OpenAI(api_key=OPENAI_API_KEY)

        print(f"VectorRAG initialized. Collection: {collection_name}")

    def index_documents(self, documents: List[Dict[str, str]], show_progress: bool = True):
        """
        Index documents into the vector store.

        Args:
            documents: List of dicts with 'doc_id', 'title', 'text'
            show_progress: Whether to show progress bar
        """
        from tqdm import tqdm

        all_chunks = []
        all_ids = []
        all_metadatas = []

        iterator = tqdm(documents, desc="Chunking documents") if show_progress else documents

        for doc in iterator:
            # Chunk the document
            chunks = chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)

            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc['doc_id']}_chunk_{i}"
                all_chunks.append(chunk)
                all_ids.append(chunk_id)
                all_metadatas.append({
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "chunk_index": i
                })

        # Generate embeddings in batches
        print(f"Generating embeddings for {len(all_chunks)} chunks...")
        embeddings = self.embedding_model.encode(
            all_chunks,
            show_progress_bar=show_progress,
            batch_size=32
        )

        # Add to collection
        print("Adding to ChromaDB...")
        self.collection.add(
            ids=all_ids,
            embeddings=embeddings.tolist(),
            documents=all_chunks,
            metadatas=all_metadatas
        )

        print(f"Indexed {len(all_chunks)} chunks from {len(documents)} documents")

    def retrieve(self, query: str, top_k: int = VECTOR_TOP_K) -> Tuple[List[str], float]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: The search query
            top_k: Number of results to return

        Returns:
            Tuple of (list of relevant text chunks, retrieval time in ms)
        """
        start_time = time.time()

        # Encode query
        query_embedding = self.embedding_model.encode(query).tolist()

        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieval_time = (time.time() - start_time) * 1000

        documents = results["documents"][0] if results["documents"] else []

        return documents, retrieval_time

    def generate_answer(self, query: str, context: str) -> Tuple[str, float]:
        """
        Generate answer using LLM.

        Args:
            query: The question
            context: Retrieved context

        Returns:
            Tuple of (answer string, generation time in ms)
        """
        start_time = time.time()

        prompt = f"""Answer the question based on the given context. Be concise and direct.
If the answer cannot be found in the context, say "I don't know."

Context:
{context}

Question: {query}

Answer:"""

        response = self.llm_client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS
        )

        answer = response.choices[0].message.content.strip()
        generation_time = (time.time() - start_time) * 1000

        return answer, generation_time

    def query(self, question: str, top_k: int = VECTOR_TOP_K) -> Dict[str, Any]:
        """
        Full RAG pipeline: retrieve and generate.

        Args:
            question: The question to answer
            top_k: Number of documents to retrieve

        Returns:
            Dict with answer, retrieved docs, and timing info
        """
        total_start = time.time()

        # Retrieve
        documents, retrieval_time = self.retrieve(question, top_k)

        # Format context
        context = format_context(documents)

        # Generate
        answer, generation_time = self.generate_answer(question, context)

        total_time = (time.time() - total_start) * 1000

        return {
            "question": question,
            "answer": answer,
            "retrieved_docs": documents,
            "context": context,
            "timing": {
                "retrieval_ms": retrieval_time,
                "generation_ms": generation_time,
                "total_ms": total_time
            }
        }

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the indexed collection."""
        return {
            "collection_name": self.collection.name,
            "num_chunks": self.collection.count(),
            "embedding_model": EMBEDDING_MODEL
        }


def build_vector_index(samples: List[Dict[str, Any]], collection_name: str = "hotpotqa") -> VectorRAG:
    """
    Build vector index from HotpotQA samples.

    Args:
        samples: List of HotpotQA samples
        collection_name: Name for the collection

    Returns:
        Initialized VectorRAG instance with indexed documents
    """
    from .data_loader import get_corpus_from_samples

    # Extract corpus
    corpus = get_corpus_from_samples(samples)
    print(f"Extracted {len(corpus)} documents from {len(samples)} samples")

    # Initialize and index
    vector_rag = VectorRAG(collection_name)
    vector_rag.index_documents(corpus)

    return vector_rag


if __name__ == "__main__":
    # Test the Vector RAG pipeline
    from .data_loader import load_samples

    # Load samples
    samples = load_samples("hotpotqa_100.json")

    # Build index
    vector_rag = build_vector_index(samples, "hotpotqa_test")

    # Print stats
    print("\n" + "="*50)
    print("Collection Stats:")
    print(vector_rag.get_collection_stats())

    # Test query
    test_question = samples[0]["question"]
    expected_answer = samples[0]["answer"]

    print("\n" + "="*50)
    print(f"Test Question: {test_question}")
    print(f"Expected Answer: {expected_answer}")

    result = vector_rag.query(test_question)

    print(f"\nGenerated Answer: {result['answer']}")
    print(f"\nTiming:")
    print(f"  Retrieval: {result['timing']['retrieval_ms']:.1f}ms")
    print(f"  Generation: {result['timing']['generation_ms']:.1f}ms")
    print(f"  Total: {result['timing']['total_ms']:.1f}ms")

"""
Vector RAG Implementation matching the paper methodology.

Paper: "RAG vs. GraphRAG: A Systematic Evaluation and Key Insights"
Section 3.1 — Semantic similarity-based retrieval:
  - Split text into ~256-token chunks
  - Embed with OpenAI text-embedding-ada-002
  - Retrieve top-10 chunks by cosine similarity
  - Generate answer with LLM
"""
import time
from typing import List, Dict, Any, Tuple
import chromadb
from openai import OpenAI

from .config import (
    EMBEDDING_MODEL, VECTOR_TOP_K, CHUNK_SIZE, CHUNK_OVERLAP,
    OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS,
    EMBEDDINGS_DIR
)
from .utils import chunk_text, format_context, apply_max_tokens_param, supports_temperature


class VectorRAG:
    """Vanilla semantic-similarity RAG (paper Section 3.1)."""

    def __init__(self, collection_name: str = "hotpotqa", rebuild_index: bool = False, llm_model: str = None):
        if not OPENAI_API_KEY:
            raise RuntimeError("OPENAI_API_KEY not set.")

        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.llm_model = llm_model or LLM_MODEL

        # ChromaDB persistent storage
        persist_path = str(EMBEDDINGS_DIR / "chroma_db")
        self.chroma_client = chromadb.PersistentClient(path=persist_path)

        if rebuild_index:
            try:
                self.chroma_client.delete_collection(name=collection_name)
                print(f"Deleted existing collection: {collection_name}")
            except Exception:
                pass

        collection_metadata = {
            "hnsw:space": "cosine",
            "embedding_model": EMBEDDING_MODEL
        }

        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata=collection_metadata
        )

        # Validate embedding model consistency
        if self.collection.count() > 0:
            existing_meta = self.collection.metadata or {}
            stored_model = existing_meta.get("embedding_model")
            if stored_model and stored_model != EMBEDDING_MODEL:
                raise RuntimeError(
                    f"Embedding mismatch: collection uses {stored_model} "
                    f"but config is {EMBEDDING_MODEL}. Use rebuild_index=True."
                )

        print(f"VectorRAG initialized (embedding={EMBEDDING_MODEL}, "
              f"top_k={VECTOR_TOP_K}, chunk_size={CHUNK_SIZE})")

    def _get_embeddings(self, texts: List[str], show_progress: bool = False) -> List[List[float]]:
        """Get embeddings using OpenAI API."""
        from tqdm import tqdm

        all_embeddings = []
        batch_size = 100

        iterator = range(0, len(texts), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating embeddings")

        for i in iterator:
            batch = texts[i:i + batch_size]
            response = self.client.embeddings.create(
                model=EMBEDDING_MODEL,
                input=batch
            )
            batch_embeddings = [item.embedding for item in response.data]
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def index_documents(self, documents: List[Dict[str, str]], show_progress: bool = True):
        """Index documents with bounded memory: chunk -> embed -> store in small batches."""
        from tqdm import tqdm

        # Keep buffers small so 10k+ sample runs fit on lower-RAM machines.
        chunk_buffer_size = 1200
        insert_batch_size = 400

        chunk_buffer: List[str] = []
        id_buffer: List[str] = []
        metadata_buffer: List[Dict[str, Any]] = []

        doc_count = 0
        chunk_count = 0

        chunk_progress = None
        if show_progress:
            chunk_progress = tqdm(desc="Indexing chunks", unit="chunk")

        def flush_buffer():
            nonlocal chunk_count
            if not chunk_buffer:
                return

            embeddings = self._get_embeddings(chunk_buffer, show_progress=False)

            for i in range(0, len(chunk_buffer), insert_batch_size):
                end_idx = min(i + insert_batch_size, len(chunk_buffer))
                self.collection.add(
                    ids=id_buffer[i:end_idx],
                    embeddings=embeddings[i:end_idx],
                    documents=chunk_buffer[i:end_idx],
                    metadatas=metadata_buffer[i:end_idx]
                )

            chunk_count += len(chunk_buffer)
            if chunk_progress is not None:
                chunk_progress.update(len(chunk_buffer))

            chunk_buffer.clear()
            id_buffer.clear()
            metadata_buffer.clear()

        for doc in tqdm(documents, desc="Chunking documents", disable=not show_progress):
            doc_count += 1
            chunks = chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc['doc_id']}_chunk_{i}"
                chunk_buffer.append(chunk)
                id_buffer.append(chunk_id)
                metadata_buffer.append({
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "chunk_index": i
                })

                if len(chunk_buffer) >= chunk_buffer_size:
                    flush_buffer()

        flush_buffer()

        if chunk_progress is not None:
            chunk_progress.close()

        if chunk_count == 0:
            print("No chunks to index")
            return

        print(f"Indexed {chunk_count} chunks from {doc_count} documents")

    def retrieve(
        self,
        query: str,
        top_k: int = VECTOR_TOP_K,
        include_metadata: bool = False
    ) -> Tuple[List[str], float]:
        """Retrieve top-k chunks by semantic similarity."""
        start_time = time.time()

        query_embedding = self._get_embeddings([query])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        retrieval_time = (time.time() - start_time) * 1000

        documents = results["documents"][0] if results["documents"] else []
        metadatas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
        distances = results.get("distances", [[]])[0] if results.get("distances") else []

        if include_metadata:
            return documents, retrieval_time, metadatas, distances

        return documents, retrieval_time

    def generate_answer(self, query: str, context: str) -> Tuple[str, float]:
        """Generate answer using LLM with retrieved context."""
        start_time = time.time()

        prompt = f"""You are a precise question-answering system. Answer the question using ONLY the provided context.

Rules:
- Give a SHORT, DIRECT answer (1-5 words when possible)
- For yes/no questions, answer "yes" or "no"
- For names, dates, or numbers, give just the name/date/number
- If the answer is not in the context, say "unknown"

Context:
{context}

Question: {query}

Answer (be concise):"""

        params = {
            "model": self.llm_model,
            "messages": [{"role": "user", "content": prompt}]
        }
        params = apply_max_tokens_param(params, self.llm_model, LLM_MAX_TOKENS)
        if LLM_TEMPERATURE is not None and supports_temperature(self.llm_model):
            params["temperature"] = LLM_TEMPERATURE

        response = self.client.chat.completions.create(**params)

        answer = response.choices[0].message.content.strip()
        generation_time = (time.time() - start_time) * 1000

        return answer, generation_time

    def query(self, question: str, top_k: int = VECTOR_TOP_K) -> Dict[str, Any]:
        """Full RAG pipeline: retrieve → generate."""
        total_start = time.time()

        documents, retrieval_time = self.retrieve(question, top_k)
        context = format_context(documents)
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
        return {
            "collection_name": self.collection.name,
            "num_chunks": self.collection.count(),
            "embedding_model": EMBEDDING_MODEL
        }


def build_vector_index(samples: List[Dict[str, Any]], collection_name: str = "hotpotqa") -> VectorRAG:
    """Build vector index from samples."""
    from .data_loader import get_corpus_from_samples

    corpus = get_corpus_from_samples(samples)
    print(f"Extracted {len(corpus)} documents from {len(samples)} samples")

    vector_rag = VectorRAG(collection_name)
    vector_rag.index_documents(corpus)

    return vector_rag


if __name__ == "__main__":
    from .data_loader import load_samples

    samples = load_samples("hotpotqa_100.json")
    vector_rag = build_vector_index(samples, "hotpotqa_test")

    print("\n" + "="*50)
    print("Collection Stats:")
    print(vector_rag.get_collection_stats())

    test_question = samples[0]["question"]
    expected_answer = samples[0]["answer"]

    print(f"\nTest Question: {test_question}")
    print(f"Expected Answer: {expected_answer}")

    result = vector_rag.query(test_question)

    print(f"Generated Answer: {result['answer']}")
    print(f"Retrieval: {result['timing']['retrieval_ms']:.1f}ms")
    print(f"Generation: {result['timing']['generation_ms']:.1f}ms")

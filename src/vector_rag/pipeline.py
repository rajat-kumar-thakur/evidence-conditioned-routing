"""Complete Vector RAG pipeline implementation."""

from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import time

from src.common.config import Config, ExperimentConfig
from src.common.data_loader import Document, Chunk, TextChunker, DataLoader
from src.common.embeddings import EmbeddingModel, BaseEmbeddingModel
from src.common.llm import LLMClient, BaseLLMClient, LLMResponse
from src.common.logger import get_logger
from src.vector_rag.vector_store import VectorStore, FAISSStore, ChromaStore
from src.vector_rag.retriever import VectorRetriever

logger = get_logger(__name__)


@dataclass
class RAGResponse:
    """Structured response from the RAG pipeline."""

    answer: str
    retrieved_chunks: List[Chunk]
    retrieval_scores: List[float]
    context: str
    llm_response: LLMResponse
    total_latency_ms: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    metadata: Dict[str, Any] = None


class VectorRAGPipeline:
    """
    Complete Vector RAG Pipeline.

    Pipeline stages:
    1. Document Ingestion: Load and chunk documents
    2. Embedding: Generate embeddings for chunks
    3. Indexing: Store embeddings in vector database
    4. Retrieval: Find relevant chunks for a query
    5. Generation: Generate answer using LLM with retrieved context
    """

    # Default RAG prompt template
    DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.
Use ONLY the information from the context to answer the question.
If the context doesn't contain enough information to answer, say "I cannot answer this based on the provided context."
Be concise and accurate."""

    DEFAULT_USER_PROMPT = """Context:
{context}

Question: {question}

Please answer the question based only on the context provided above."""

    def __init__(
        self,
        embedding_model: BaseEmbeddingModel,
        llm_client: BaseLLMClient,
        vector_store: Optional[VectorStore] = None,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        top_k: int = 5,
        similarity_threshold: float = 0.0,
        system_prompt: Optional[str] = None,
        user_prompt_template: Optional[str] = None,
    ):
        """
        Initialize the Vector RAG pipeline.

        Args:
            embedding_model: Model for generating embeddings
            llm_client: LLM client for answer generation
            vector_store: Vector store (created automatically if None)
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            top_k: Number of chunks to retrieve
            similarity_threshold: Minimum similarity for retrieval
            system_prompt: Custom system prompt for LLM
            user_prompt_template: Custom user prompt template
        """
        self.embedding_model = embedding_model
        self.llm_client = llm_client
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        # Initialize vector store
        if vector_store is None:
            self.vector_store = FAISSStore(dimension=embedding_model.dimension)
        else:
            self.vector_store = vector_store

        # Initialize retriever
        self.retriever = VectorRetriever(
            embedding_model=embedding_model,
            vector_store=self.vector_store,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

        # Initialize chunker
        self.chunker = TextChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Prompts
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.user_prompt_template = user_prompt_template or self.DEFAULT_USER_PROMPT

        self._is_indexed = False

    def ingest_documents(self, documents: List[Document]) -> int:
        """
        Ingest documents into the pipeline.

        Args:
            documents: List of documents to ingest

        Returns:
            Number of chunks created
        """
        logger.info(f"Ingesting {len(documents)} documents...")

        # Chunk all documents
        all_chunks = []
        for doc in documents:
            chunks = self.chunker.chunk_document(doc)
            all_chunks.extend(chunks)

        logger.info(f"Created {len(all_chunks)} chunks")

        # Generate embeddings
        logger.info("Generating embeddings...")
        texts = [chunk.content for chunk in all_chunks]
        embeddings = self.embedding_model.embed(texts)

        # Add to vector store
        logger.info("Indexing chunks...")
        self.vector_store.add(embeddings, all_chunks)

        self._is_indexed = True
        logger.info(f"Ingestion complete. Total vectors: {self.vector_store.size}")

        return len(all_chunks)

    def ingest_from_directory(
        self,
        data_dir: Path,
        pattern: str = "**/*.txt",
    ) -> int:
        """
        Load and ingest documents from a directory.

        Args:
            data_dir: Directory containing documents
            pattern: Glob pattern for files to load

        Returns:
            Number of chunks created
        """
        loader = DataLoader(data_dir)
        documents = loader.load_documents(pattern)
        return self.ingest_documents(documents)

    def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        include_sources: bool = True,
    ) -> RAGResponse:
        """
        Query the RAG pipeline.

        Args:
            question: The question to answer
            top_k: Override default number of chunks to retrieve
            include_sources: Whether to include source metadata in context

        Returns:
            RAGResponse with answer and metadata
        """
        if not self._is_indexed:
            raise RuntimeError("No documents indexed. Call ingest_documents first.")

        total_start = time.perf_counter()

        # Retrieval
        retrieval_start = time.perf_counter()
        results = self.retriever.retrieve(question, top_k=top_k or self.top_k)
        retrieval_latency = (time.perf_counter() - retrieval_start) * 1000

        chunks = [chunk for chunk, _ in results]
        scores = [score for _, score in results]

        # Format context
        context = self.retriever.format_context(
            results, include_metadata=include_sources
        )

        # Generation
        user_prompt = self.user_prompt_template.format(
            context=context, question=question
        )

        generation_start = time.perf_counter()
        llm_response = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=self.system_prompt,
        )
        generation_latency = (time.perf_counter() - generation_start) * 1000

        total_latency = (time.perf_counter() - total_start) * 1000

        return RAGResponse(
            answer=llm_response.content,
            retrieved_chunks=chunks,
            retrieval_scores=scores,
            context=context,
            llm_response=llm_response,
            total_latency_ms=total_latency,
            retrieval_latency_ms=retrieval_latency,
            generation_latency_ms=generation_latency,
            metadata={
                "top_k": top_k or self.top_k,
                "num_chunks_retrieved": len(chunks),
                "chunk_size": self.chunk_size,
            },
        )

    def save(self, path: Path) -> None:
        """Save the pipeline state to disk."""
        path = Path(path)
        self.vector_store.save(path / "vector_store")
        logger.info(f"Pipeline saved to {path}")

    def load(self, path: Path) -> None:
        """Load the pipeline state from disk."""
        path = Path(path)
        self.vector_store.load(path / "vector_store")
        self._is_indexed = True
        logger.info(f"Pipeline loaded from {path}")

    @classmethod
    def from_config(
        cls,
        config: Config,
        experiment_config: ExperimentConfig,
    ) -> "VectorRAGPipeline":
        """
        Create a pipeline from configuration objects.

        Args:
            config: Global configuration
            experiment_config: Experiment-specific configuration

        Returns:
            Configured VectorRAGPipeline instance
        """
        # Create embedding model
        if config.openai_api_key:
            embedding_model = EmbeddingModel.create(
                provider="openai",
                api_key=config.openai_api_key,
                model_name=config.default_embedding_model,
            )
        else:
            embedding_model = EmbeddingModel.create(
                provider="sentence-transformers",
                model_name="all-MiniLM-L6-v2",
            )

        # Create LLM client
        if experiment_config.llm_provider == "openai":
            llm_client = LLMClient.create(
                provider="openai",
                api_key=config.openai_api_key,
                model=experiment_config.llm_model,
            )
        else:
            llm_client = LLMClient.create(
                provider="anthropic",
                api_key=config.anthropic_api_key,
                model=experiment_config.llm_model,
            )

        # Create vector store
        if experiment_config.vector_db == "faiss":
            vector_store = FAISSStore(dimension=embedding_model.dimension)
        elif experiment_config.vector_db == "chroma":
            vector_store = ChromaStore(
                persist_directory=config.embeddings_dir / "chroma"
            )
        else:
            vector_store = FAISSStore(dimension=embedding_model.dimension)

        return cls(
            embedding_model=embedding_model,
            llm_client=llm_client,
            vector_store=vector_store,
            chunk_size=experiment_config.chunk_size,
            chunk_overlap=experiment_config.chunk_overlap,
            top_k=experiment_config.top_k,
            similarity_threshold=experiment_config.similarity_threshold,
        )

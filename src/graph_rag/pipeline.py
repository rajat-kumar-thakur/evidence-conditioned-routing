"""Complete GraphRAG pipeline implementation."""

from pathlib import Path
from typing import List, Optional, Dict, Any, Literal
from dataclasses import dataclass
import time

from src.common.config import Config, ExperimentConfig
from src.common.data_loader import Document, DataLoader
from src.common.embeddings import EmbeddingModel, BaseEmbeddingModel
from src.common.llm import LLMClient, BaseLLMClient, LLMResponse
from src.common.logger import get_logger
from src.graph_rag.knowledge_graph import KnowledgeGraph, Entity, Relationship
from src.graph_rag.entity_extractor import EntityExtractor, SpacyExtractor, LLMExtractor
from src.graph_rag.graph_retriever import GraphRetriever, GraphContext

logger = get_logger(__name__)


@dataclass
class GraphRAGResponse:
    """Structured response from the GraphRAG pipeline."""

    answer: str
    linked_entities: List[Entity]
    subgraph_size: int
    context: str
    llm_response: LLMResponse
    total_latency_ms: float
    extraction_latency_ms: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    metadata: Dict[str, Any] = None


class GraphRAGPipeline:
    """
    Complete GraphRAG Pipeline.

    Pipeline stages:
    1. Document Ingestion: Load documents
    2. Entity Extraction: Extract entities and relationships
    3. Graph Construction: Build knowledge graph
    4. Graph Retrieval: Find relevant subgraph for query
    5. Generation: Generate answer using LLM with graph context
    """

    DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant that answers questions using knowledge from a graph database.
You will be provided with entities and their relationships extracted from documents.
Use the relationships and entity information to answer the question.
If the graph doesn't contain enough information, say "I cannot answer this based on the available knowledge graph."
Pay special attention to multi-hop relationships (A relates to B, B relates to C, therefore A connects to C).
Be concise and accurate."""

    DEFAULT_USER_PROMPT = """Knowledge Graph Context:
{context}

Question: {question}

Using the entities and relationships above, please answer the question. If the answer requires connecting multiple pieces of information (multi-hop reasoning), explain the chain of relationships."""

    def __init__(
        self,
        entity_extractor: EntityExtractor,
        llm_client: BaseLLMClient,
        embedding_model: Optional[BaseEmbeddingModel] = None,
        knowledge_graph: Optional[KnowledgeGraph] = None,
        max_hops: int = 2,
        max_entities: int = 30,
        system_prompt: Optional[str] = None,
        user_prompt_template: Optional[str] = None,
    ):
        """
        Initialize the GraphRAG pipeline.

        Args:
            entity_extractor: Extractor for entities and relationships
            llm_client: LLM client for answer generation
            embedding_model: Optional model for semantic entity matching
            knowledge_graph: Optional pre-built knowledge graph
            max_hops: Maximum hops for subgraph extraction
            max_entities: Maximum entities in context
            system_prompt: Custom system prompt for LLM
            user_prompt_template: Custom user prompt template
        """
        self.entity_extractor = entity_extractor
        self.llm_client = llm_client
        self.embedding_model = embedding_model
        self.max_hops = max_hops
        self.max_entities = max_entities

        # Initialize knowledge graph
        self.kg = knowledge_graph or KnowledgeGraph()

        # Retriever will be initialized after graph is built
        self._retriever: Optional[GraphRetriever] = None

        # Prompts
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self.user_prompt_template = user_prompt_template or self.DEFAULT_USER_PROMPT

        self._is_built = False

    def _init_retriever(self):
        """Initialize or reinitialize the retriever."""
        self._retriever = GraphRetriever(
            knowledge_graph=self.kg,
            embedding_model=self.embedding_model,
            max_hops=self.max_hops,
            max_entities=self.max_entities,
        )

    def ingest_documents(self, documents: List[Document]) -> Dict[str, int]:
        """
        Ingest documents by extracting entities and building the knowledge graph.

        Args:
            documents: List of documents to ingest

        Returns:
            Statistics about extraction
        """
        logger.info(f"Ingesting {len(documents)} documents into knowledge graph...")

        total_entities = 0
        total_relationships = 0
        entity_dedup = {}  # name_lower -> entity for deduplication

        for i, doc in enumerate(documents):
            logger.debug(f"Processing document {i+1}/{len(documents)}: {doc.doc_id}")

            # Extract entities and relationships
            result = self.entity_extractor.extract(doc)

            # Add entities with deduplication
            for entity in result.entities:
                name_key = entity.name.lower()
                if name_key in entity_dedup:
                    # Merge source docs
                    existing = entity_dedup[name_key]
                    existing.source_docs.extend(entity.source_docs)
                else:
                    self.kg.add_entity(entity)
                    entity_dedup[name_key] = entity
                    total_entities += 1

            # Add relationships
            for rel in result.relationships:
                self.kg.add_relationship(rel)
                total_relationships += 1

        # Reinitialize retriever with updated graph
        self._init_retriever()
        self._is_built = True

        stats = {
            "documents_processed": len(documents),
            "entities_extracted": total_entities,
            "relationships_extracted": total_relationships,
            "graph_density": self.kg.stats().get("density", 0),
        }

        logger.info(
            f"Ingestion complete. Entities: {total_entities}, "
            f"Relationships: {total_relationships}"
        )

        return stats

    def ingest_from_directory(
        self,
        data_dir: Path,
        pattern: str = "**/*.txt",
    ) -> Dict[str, int]:
        """
        Load and ingest documents from a directory.

        Args:
            data_dir: Directory containing documents
            pattern: Glob pattern for files to load

        Returns:
            Extraction statistics
        """
        loader = DataLoader(data_dir)
        documents = loader.load_documents(pattern)
        return self.ingest_documents(documents)

    def query(
        self,
        question: str,
        top_k_entities: int = 5,
    ) -> GraphRAGResponse:
        """
        Query the GraphRAG pipeline.

        Args:
            question: The question to answer
            top_k_entities: Number of seed entities for retrieval

        Returns:
            GraphRAGResponse with answer and metadata
        """
        if not self._is_built:
            raise RuntimeError("Knowledge graph not built. Call ingest_documents first.")

        total_start = time.perf_counter()

        # Retrieval from graph
        retrieval_start = time.perf_counter()
        graph_context = self._retriever.retrieve(question, top_k_entities=top_k_entities)
        retrieval_latency = (time.perf_counter() - retrieval_start) * 1000

        # Generation
        user_prompt = self.user_prompt_template.format(
            context=graph_context.text_representation,
            question=question,
        )

        generation_start = time.perf_counter()
        llm_response = self.llm_client.generate(
            prompt=user_prompt,
            system_prompt=self.system_prompt,
        )
        generation_latency = (time.perf_counter() - generation_start) * 1000

        total_latency = (time.perf_counter() - total_start) * 1000

        return GraphRAGResponse(
            answer=llm_response.content,
            linked_entities=graph_context.entities,
            subgraph_size=graph_context.subgraph.num_entities,
            context=graph_context.text_representation,
            llm_response=llm_response,
            total_latency_ms=total_latency,
            extraction_latency_ms=0,  # No extraction at query time
            retrieval_latency_ms=retrieval_latency,
            generation_latency_ms=generation_latency,
            metadata={
                "top_k_entities": top_k_entities,
                "retrieval_metadata": graph_context.retrieval_metadata,
                "graph_stats": self.kg.stats(),
            },
        )

    def save(self, path: Path) -> None:
        """Save the pipeline state (knowledge graph) to disk."""
        path = Path(path)
        self.kg.save(path / "knowledge_graph")
        logger.info(f"Pipeline saved to {path}")

    def load(self, path: Path) -> None:
        """Load the pipeline state from disk."""
        path = Path(path)
        self.kg.load(path / "knowledge_graph")
        self._init_retriever()
        self._is_built = True
        logger.info(f"Pipeline loaded from {path}")

    @classmethod
    def from_config(
        cls,
        config: Config,
        experiment_config: ExperimentConfig,
    ) -> "GraphRAGPipeline":
        """
        Create a pipeline from configuration objects.

        Args:
            config: Global configuration
            experiment_config: Experiment-specific configuration

        Returns:
            Configured GraphRAGPipeline instance
        """
        # Create entity extractor
        if experiment_config.entity_extraction_method == "llm":
            llm_for_extraction = LLMClient.create(
                provider=experiment_config.llm_provider,
                api_key=(
                    config.openai_api_key
                    if experiment_config.llm_provider == "openai"
                    else config.anthropic_api_key
                ),
                model=experiment_config.llm_model,
            )
            entity_extractor = LLMExtractor(llm_for_extraction)
        else:
            entity_extractor = SpacyExtractor()

        # Create LLM client for generation
        llm_client = LLMClient.create(
            provider=experiment_config.llm_provider,
            api_key=(
                config.openai_api_key
                if experiment_config.llm_provider == "openai"
                else config.anthropic_api_key
            ),
            model=experiment_config.llm_model,
        )

        # Create optional embedding model for semantic entity matching
        embedding_model = None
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

        return cls(
            entity_extractor=entity_extractor,
            llm_client=llm_client,
            embedding_model=embedding_model,
            max_hops=experiment_config.max_hops,
            max_entities=30,
        )

"""Graph-based retrieval for the GraphRAG pipeline."""

from typing import List, Tuple, Optional, Set, Dict, Any
from dataclasses import dataclass

from src.common.embeddings import BaseEmbeddingModel
from src.common.logger import get_logger
from src.graph_rag.knowledge_graph import KnowledgeGraph, Entity

logger = get_logger(__name__)


@dataclass
class GraphContext:
    """Context retrieved from the knowledge graph."""

    entities: List[Entity]
    subgraph: KnowledgeGraph
    paths: List[List[str]]  # Paths between relevant entities
    text_representation: str
    retrieval_metadata: Dict[str, Any]


class GraphRetriever:
    """
    Retriever component for GraphRAG pipeline.

    Handles:
    - Entity linking from query to graph
    - Subgraph extraction
    - Path finding between entities
    - Context formatting for LLM
    """

    def __init__(
        self,
        knowledge_graph: KnowledgeGraph,
        embedding_model: Optional[BaseEmbeddingModel] = None,
        max_hops: int = 2,
        max_entities: int = 20,
        max_paths: int = 5,
    ):
        """
        Initialize the graph retriever.

        Args:
            knowledge_graph: The knowledge graph to query
            embedding_model: Optional embedding model for semantic entity matching
            max_hops: Maximum hops for subgraph extraction
            max_entities: Maximum entities in context
            max_paths: Maximum paths to return
        """
        self.kg = knowledge_graph
        self.embedding_model = embedding_model
        self.max_hops = max_hops
        self.max_entities = max_entities
        self.max_paths = max_paths

        # Build entity embeddings if model provided
        self._entity_embeddings = None
        self._entity_ids = None
        if embedding_model and knowledge_graph.num_entities > 0:
            self._build_entity_index()

    def _build_entity_index(self):
        """Build embeddings for all entities for semantic matching."""
        import numpy as np

        entity_texts = []
        self._entity_ids = []

        for entity in self.kg.entities.values():
            # Create searchable text representation
            text = f"{entity.name} ({entity.entity_type})"
            entity_texts.append(text)
            self._entity_ids.append(entity.id)

        if entity_texts:
            self._entity_embeddings = self.embedding_model.embed(entity_texts)
            logger.info(f"Built entity index with {len(entity_texts)} entities")

    def link_entities(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.3,
    ) -> List[Tuple[Entity, float]]:
        """
        Find entities in the graph that match the query.

        Uses both:
        1. Exact/fuzzy name matching
        2. Semantic embedding similarity (if available)

        Args:
            query: The search query
            top_k: Number of entities to return
            threshold: Minimum similarity threshold

        Returns:
            List of (entity, score) tuples
        """
        results = []
        seen_ids = set()

        # 1. Extract potential entity mentions from query
        # Simple approach: look for capitalized words and noun phrases
        import re

        words = query.split()
        potential_mentions = []

        # Capitalized words (potential named entities)
        for word in words:
            if word[0].isupper() and len(word) > 1:
                potential_mentions.append(word.strip(".,?!"))

        # Also try consecutive capitalized words
        cap_pattern = r"[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*"
        potential_mentions.extend(re.findall(cap_pattern, query))

        # Also add important query terms
        important_words = [w for w in words if len(w) > 3 and w.lower() not in
                         {"what", "when", "where", "which", "does", "have", "with", "from", "that", "this", "about"}]
        potential_mentions.extend(important_words)

        # 2. Name-based matching
        for mention in potential_mentions:
            entities = self.kg.find_entities_by_name(mention, fuzzy=True)
            for entity in entities:
                if entity.id not in seen_ids:
                    # Higher score for exact match
                    score = 1.0 if entity.name.lower() == mention.lower() else 0.7
                    results.append((entity, score))
                    seen_ids.add(entity.id)

        # 3. Semantic matching (if embeddings available)
        if self._entity_embeddings is not None and self.embedding_model:
            import numpy as np

            query_embedding = self.embedding_model.embed_query(query)

            # Cosine similarity
            similarities = np.dot(self._entity_embeddings, query_embedding)
            similarities = similarities / (
                np.linalg.norm(self._entity_embeddings, axis=1)
                * np.linalg.norm(query_embedding)
                + 1e-8
            )

            # Get top matches
            top_indices = np.argsort(similarities)[::-1][:top_k * 2]

            for idx in top_indices:
                entity_id = self._entity_ids[idx]
                score = float(similarities[idx])

                if score >= threshold and entity_id not in seen_ids:
                    entity = self.kg.get_entity(entity_id)
                    if entity:
                        results.append((entity, score))
                        seen_ids.add(entity_id)

        # Sort by score and return top_k
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def retrieve(
        self,
        query: str,
        top_k_entities: int = 5,
    ) -> GraphContext:
        """
        Retrieve relevant graph context for a query.

        Args:
            query: The search query
            top_k_entities: Number of seed entities to start with

        Returns:
            GraphContext with entities, subgraph, and text representation
        """
        # Link query to entities
        linked_entities = self.link_entities(query, top_k=top_k_entities)

        if not linked_entities:
            logger.warning(f"No entities found for query: {query[:50]}...")
            return GraphContext(
                entities=[],
                subgraph=KnowledgeGraph(),
                paths=[],
                text_representation="No relevant entities found in the knowledge graph.",
                retrieval_metadata={"num_linked_entities": 0},
            )

        entities = [e for e, _ in linked_entities]
        entity_ids = [e.id for e in entities]

        # Extract subgraph around linked entities
        subgraph = self.kg.get_subgraph(
            seed_entities=entity_ids,
            max_hops=self.max_hops,
            max_nodes=self.max_entities,
        )

        # Find interesting paths between entities
        paths = []
        if len(entity_ids) >= 2:
            for i, source_id in enumerate(entity_ids[:3]):  # Limit path search
                for target_id in entity_ids[i + 1 : i + 4]:
                    found_paths = self.kg.find_paths(
                        source_id, target_id, max_length=self.max_hops + 1
                    )
                    paths.extend(found_paths[: self.max_paths - len(paths)])
                    if len(paths) >= self.max_paths:
                        break
                if len(paths) >= self.max_paths:
                    break

        # Format as text for LLM
        text_repr = self._format_context(entities, subgraph, paths)

        return GraphContext(
            entities=entities,
            subgraph=subgraph,
            paths=paths,
            text_representation=text_repr,
            retrieval_metadata={
                "num_linked_entities": len(linked_entities),
                "entity_scores": [(e.name, s) for e, s in linked_entities],
                "subgraph_nodes": subgraph.num_entities,
                "subgraph_edges": subgraph.num_relationships,
                "num_paths": len(paths),
            },
        )

    def _format_context(
        self,
        entities: List[Entity],
        subgraph: KnowledgeGraph,
        paths: List[List[str]],
    ) -> str:
        """Format retrieved graph context as text for LLM."""
        parts = []

        # 1. Key entities
        parts.append("## Key Entities")
        for entity in entities[:10]:
            props = ", ".join(f"{k}: {v}" for k, v in entity.properties.items())
            line = f"- {entity.name} ({entity.entity_type})"
            if props:
                line += f" [{props}]"
            parts.append(line)

        # 2. Relationships (as triples)
        parts.append("\n## Relationships")
        parts.append(subgraph.to_text(max_triples=50))

        # 3. Paths (if any)
        if paths:
            parts.append("\n## Connection Paths")
            for i, path in enumerate(paths[:5], 1):
                path_names = []
                for node_id in path:
                    entity = self.kg.get_entity(node_id)
                    if entity:
                        path_names.append(entity.name)
                    else:
                        path_names.append(node_id)
                parts.append(f"{i}. {' → '.join(path_names)}")

        return "\n".join(parts)

"""Knowledge Graph data structures and storage."""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Set, Any, Iterator
from pathlib import Path
import json

from src.common.logger import get_logger

logger = get_logger(__name__)


@dataclass
class Entity:
    """Represents an entity (node) in the knowledge graph."""

    id: str
    name: str
    entity_type: str  # e.g., PERSON, ORG, LOCATION, CONCEPT
    properties: Dict[str, Any] = field(default_factory=dict)
    source_docs: List[str] = field(default_factory=list)  # Document IDs

    def __hash__(self):
        return hash(self.id)

    def __eq__(self, other):
        if isinstance(other, Entity):
            return self.id == other.id
        return False


@dataclass
class Relationship:
    """Represents a relationship (edge) in the knowledge graph."""

    source_id: str
    target_id: str
    relation_type: str  # e.g., WORKS_FOR, LOCATED_IN, RELATED_TO
    properties: Dict[str, Any] = field(default_factory=dict)
    source_docs: List[str] = field(default_factory=list)
    weight: float = 1.0

    def __hash__(self):
        return hash((self.source_id, self.target_id, self.relation_type))


class KnowledgeGraph:
    """
    In-memory Knowledge Graph using NetworkX.

    Provides methods for:
    - Adding entities and relationships
    - Graph traversal and querying
    - Subgraph extraction
    - Persistence
    """

    def __init__(self):
        import networkx as nx

        self.graph = nx.DiGraph()
        self.entities: Dict[str, Entity] = {}
        self.entity_name_index: Dict[str, Set[str]] = {}  # name -> entity_ids

    def add_entity(self, entity: Entity) -> None:
        """Add an entity to the graph."""
        self.entities[entity.id] = entity
        self.graph.add_node(
            entity.id,
            name=entity.name,
            entity_type=entity.entity_type,
            properties=entity.properties,
        )

        # Index by name for lookup
        name_lower = entity.name.lower()
        if name_lower not in self.entity_name_index:
            self.entity_name_index[name_lower] = set()
        self.entity_name_index[name_lower].add(entity.id)

    def add_relationship(self, relationship: Relationship) -> None:
        """Add a relationship to the graph."""
        self.graph.add_edge(
            relationship.source_id,
            relationship.target_id,
            relation_type=relationship.relation_type,
            properties=relationship.properties,
            weight=relationship.weight,
        )

    def get_entity(self, entity_id: str) -> Optional[Entity]:
        """Get an entity by ID."""
        return self.entities.get(entity_id)

    def find_entities_by_name(self, name: str, fuzzy: bool = False) -> List[Entity]:
        """Find entities by name."""
        name_lower = name.lower()

        if fuzzy:
            # Simple fuzzy matching - contains substring
            matching_ids = set()
            for indexed_name, ids in self.entity_name_index.items():
                if name_lower in indexed_name or indexed_name in name_lower:
                    matching_ids.update(ids)
            return [self.entities[eid] for eid in matching_ids]
        else:
            entity_ids = self.entity_name_index.get(name_lower, set())
            return [self.entities[eid] for eid in entity_ids]

    def find_entities_by_type(self, entity_type: str) -> List[Entity]:
        """Find all entities of a given type."""
        return [e for e in self.entities.values() if e.entity_type == entity_type]

    def get_neighbors(
        self,
        entity_id: str,
        direction: str = "both",
        relation_types: Optional[List[str]] = None,
    ) -> List[tuple]:
        """
        Get neighboring entities.

        Args:
            entity_id: Source entity ID
            direction: "in", "out", or "both"
            relation_types: Filter by relationship types

        Returns:
            List of (neighbor_entity, relationship_type, direction) tuples
        """
        neighbors = []

        if direction in ("out", "both"):
            for _, target, data in self.graph.out_edges(entity_id, data=True):
                rel_type = data.get("relation_type", "RELATED")
                if relation_types is None or rel_type in relation_types:
                    if target in self.entities:
                        neighbors.append((self.entities[target], rel_type, "out"))

        if direction in ("in", "both"):
            for source, _, data in self.graph.in_edges(entity_id, data=True):
                rel_type = data.get("relation_type", "RELATED")
                if relation_types is None or rel_type in relation_types:
                    if source in self.entities:
                        neighbors.append((self.entities[source], rel_type, "in"))

        return neighbors

    def get_subgraph(
        self,
        seed_entities: List[str],
        max_hops: int = 2,
        max_nodes: int = 50,
    ) -> "KnowledgeGraph":
        """
        Extract a subgraph around seed entities.

        Args:
            seed_entities: Starting entity IDs
            max_hops: Maximum distance from seed entities
            max_nodes: Maximum number of nodes in subgraph

        Returns:
            New KnowledgeGraph containing the subgraph
        """
        import networkx as nx

        # BFS to find nodes within max_hops
        visited = set(seed_entities)
        frontier = set(seed_entities)

        for _ in range(max_hops):
            if len(visited) >= max_nodes:
                break

            new_frontier = set()
            for node in frontier:
                for neighbor in self.graph.successors(node):
                    if neighbor not in visited and len(visited) < max_nodes:
                        visited.add(neighbor)
                        new_frontier.add(neighbor)
                for neighbor in self.graph.predecessors(node):
                    if neighbor not in visited and len(visited) < max_nodes:
                        visited.add(neighbor)
                        new_frontier.add(neighbor)

            frontier = new_frontier

        # Create subgraph
        subgraph = KnowledgeGraph()
        for node_id in visited:
            if node_id in self.entities:
                subgraph.add_entity(self.entities[node_id])

        # Add edges between visited nodes
        for source in visited:
            for target in self.graph.successors(source):
                if target in visited:
                    edge_data = self.graph.get_edge_data(source, target)
                    subgraph.add_relationship(
                        Relationship(
                            source_id=source,
                            target_id=target,
                            relation_type=edge_data.get("relation_type", "RELATED"),
                            properties=edge_data.get("properties", {}),
                            weight=edge_data.get("weight", 1.0),
                        )
                    )

        return subgraph

    def find_paths(
        self,
        source_id: str,
        target_id: str,
        max_length: int = 4,
    ) -> List[List[str]]:
        """Find all paths between two entities."""
        import networkx as nx

        try:
            paths = list(
                nx.all_simple_paths(
                    self.graph, source_id, target_id, cutoff=max_length
                )
            )
            return paths
        except nx.NetworkXError:
            return []

    def to_text(self, max_triples: int = 100) -> str:
        """Convert graph to text representation for LLM context."""
        lines = []
        count = 0

        for source, target, data in self.graph.edges(data=True):
            if count >= max_triples:
                lines.append(f"... and {self.graph.number_of_edges() - count} more relationships")
                break

            source_entity = self.entities.get(source)
            target_entity = self.entities.get(target)

            if source_entity and target_entity:
                rel_type = data.get("relation_type", "RELATED_TO")
                line = f"{source_entity.name} --[{rel_type}]--> {target_entity.name}"
                lines.append(line)
                count += 1

        return "\n".join(lines)

    def save(self, path: Path) -> None:
        """Save graph to disk."""
        import networkx as nx

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save graph structure
        nx.write_graphml(self.graph, str(path / "graph.graphml"))

        # Save entities
        entities_data = {
            eid: {
                "id": e.id,
                "name": e.name,
                "entity_type": e.entity_type,
                "properties": e.properties,
                "source_docs": e.source_docs,
            }
            for eid, e in self.entities.items()
        }
        with open(path / "entities.json", "w") as f:
            json.dump(entities_data, f, indent=2)

        logger.info(f"Saved knowledge graph to {path}")

    def load(self, path: Path) -> None:
        """Load graph from disk."""
        import networkx as nx

        path = Path(path)

        # Load graph structure
        self.graph = nx.read_graphml(str(path / "graph.graphml"))

        # Load entities
        with open(path / "entities.json") as f:
            entities_data = json.load(f)

        self.entities = {}
        self.entity_name_index = {}

        for eid, data in entities_data.items():
            entity = Entity(
                id=data["id"],
                name=data["name"],
                entity_type=data["entity_type"],
                properties=data.get("properties", {}),
                source_docs=data.get("source_docs", []),
            )
            self.entities[eid] = entity

            name_lower = entity.name.lower()
            if name_lower not in self.entity_name_index:
                self.entity_name_index[name_lower] = set()
            self.entity_name_index[name_lower].add(eid)

        logger.info(f"Loaded knowledge graph from {path}")

    @property
    def num_entities(self) -> int:
        return len(self.entities)

    @property
    def num_relationships(self) -> int:
        return self.graph.number_of_edges()

    def stats(self) -> Dict[str, Any]:
        """Get graph statistics."""
        import networkx as nx

        entity_types = {}
        for e in self.entities.values():
            entity_types[e.entity_type] = entity_types.get(e.entity_type, 0) + 1

        return {
            "num_entities": self.num_entities,
            "num_relationships": self.num_relationships,
            "entity_types": entity_types,
            "density": nx.density(self.graph) if self.num_entities > 0 else 0,
            "is_connected": nx.is_weakly_connected(self.graph)
            if self.num_entities > 0
            else True,
        }

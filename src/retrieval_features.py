"""
Retrieval-stage feature extraction for augmented router training.

Adds 10 retrieval probe features to the existing 399d query-only features:
  Vector probe (5d):  mean_sim, max_sim, min_sim, std_sim, high_conf_fraction
  Graph probe  (3d):  entity_coverage, max_degree_normalized, num_matched_normalized
  Comparative  (2d):  high_vec_confidence, high_graph_coverage
"""
import pickle
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from pathlib import Path

from .config import (
    VECTOR_TOP_K, EMBEDDINGS_DIR,
    VEC_CONFIDENCE_THRESHOLD, GRAPH_COVERAGE_THRESHOLD,
    VEC_HIGH_CONF_SIM_THRESHOLD, RETRIEVAL_FEATURE_DIM,
)
from .vector_rag import VectorRAG
from .graph_rag import GraphRAG


class RetrievalFeatureExtractor:
    """Extract retrieval-stage probe features from both RAG systems."""

    def __init__(
        self,
        vector_rag: VectorRAG,
        graph_rag: GraphRAG,
        vector_top_k: int = VECTOR_TOP_K,
    ):
        self.vector_rag = vector_rag
        self.graph_rag = graph_rag
        self.vector_top_k = vector_top_k

        # Precompute graph-level normalization constant
        if graph_rag.graph.number_of_nodes() > 0:
            self._max_degree = max(dict(graph_rag.graph.degree()).values())
        else:
            self._max_degree = 1

        print(f"RetrievalFeatureExtractor initialized "
              f"(top_k={vector_top_k}, max_degree={self._max_degree})")

    def extract_vector_probe(self, query: str) -> np.ndarray:
        """
        Extract 5d vector probe features from ChromaDB retrieval.

        Features:
          0. mean_sim:  mean cosine similarity of top-k results
          1. max_sim:   max cosine similarity
          2. min_sim:   min cosine similarity
          3. std_sim:   std dev of similarities
          4. high_conf_fraction: fraction of results with sim > threshold

        Returns:
            np.ndarray of shape (5,)
        """
        try:
            _, _, _, distances = self.vector_rag.retrieve(
                query, top_k=self.vector_top_k, include_metadata=True
            )
        except Exception:
            return np.zeros(5, dtype=np.float32)

        if not distances:
            return np.zeros(5, dtype=np.float32)

        # ChromaDB cosine space returns cosine distances; similarity = 1 - distance
        sims = np.array([1.0 - d for d in distances], dtype=np.float32)
        sims = np.clip(sims, 0.0, 1.0)

        mean_sim = float(np.mean(sims))
        max_sim = float(np.max(sims))
        min_sim = float(np.min(sims))
        std_sim = float(np.std(sims))
        high_conf_fraction = float(
            np.sum(sims > VEC_HIGH_CONF_SIM_THRESHOLD) / len(sims)
        )

        return np.array(
            [mean_sim, max_sim, min_sim, std_sim, high_conf_fraction],
            dtype=np.float32,
        )

    def extract_graph_probe(self, query: str) -> np.ndarray:
        """
        Extract 3d graph probe features from KG entity matching.

        Features:
          0. entity_coverage:       matched_entities / extracted_entities
          1. max_degree_normalized: max degree of matched entities / max_degree_in_graph
          2. num_matched_normalized: num_matched / num_extracted (capped at 1.0)

        Returns:
            np.ndarray of shape (3,)
        """
        # Extract entities from query using SpaCy (same as during retrieval)
        if self.graph_rag.use_spacy and self.graph_rag.nlp is not None:
            query_entities = self.graph_rag._extract_entities_spacy(query)
        else:
            query_entities = self.graph_rag._extract_entities_llm(query)

        if not query_entities:
            return np.zeros(3, dtype=np.float32)

        # Match to KG entities
        matched_entities, entity_scores = self.graph_rag._match_entities(
            query_entities
        )

        num_extracted = len(query_entities)
        num_matched = len(matched_entities)

        # Feature 0: coverage ratio
        entity_coverage = min(num_matched / max(num_extracted, 1), 1.0)

        # Feature 1: max degree of matched entities (normalized)
        max_degree = 0
        for ent in matched_entities:
            if self.graph_rag.graph.has_node(ent):
                deg = self.graph_rag.graph.degree(ent)
                if deg > max_degree:
                    max_degree = deg
        max_degree_normalized = min(
            max_degree / max(self._max_degree, 1), 1.0
        )

        # Feature 2: num matched normalized by num extracted
        num_matched_normalized = min(num_matched / max(num_extracted, 1), 1.0)

        return np.array(
            [entity_coverage, max_degree_normalized, num_matched_normalized],
            dtype=np.float32,
        )

    def extract_comparative(
        self, vec_probe: np.ndarray, graph_probe: np.ndarray
    ) -> np.ndarray:
        """
        Extract 2d comparative features from vector and graph probes.

        Features:
          0. high_vec_confidence:  1 if max_sim > VEC_CONFIDENCE_THRESHOLD
          1. high_graph_coverage:  1 if entity_coverage > GRAPH_COVERAGE_THRESHOLD

        Returns:
            np.ndarray of shape (2,)
        """
        max_sim = vec_probe[1]  # index 1 = max_sim
        entity_coverage = graph_probe[0]  # index 0 = entity_coverage

        high_vec = float(max_sim > VEC_CONFIDENCE_THRESHOLD)
        high_graph = float(entity_coverage > GRAPH_COVERAGE_THRESHOLD)

        return np.array([high_vec, high_graph], dtype=np.float32)

    def extract_features(self, query: str) -> np.ndarray:
        """
        Extract all 10 retrieval probe features for a single query.

        Returns:
            np.ndarray of shape (10,)
        """
        vec_probe = self.extract_vector_probe(query)
        graph_probe = self.extract_graph_probe(query)
        comparative = self.extract_comparative(vec_probe, graph_probe)
        return np.concatenate([vec_probe, graph_probe, comparative])

    def extract_batch(
        self, queries: List[str], show_progress: bool = True
    ) -> np.ndarray:
        """
        Extract retrieval features for a batch of queries.

        Each query requires one OpenAI embedding API call (for ChromaDB).
        Graph probe is fully local.

        Returns:
            np.ndarray of shape (n_queries, 10)
        """
        from tqdm import tqdm

        n = len(queries)
        features = np.zeros((n, RETRIEVAL_FEATURE_DIM), dtype=np.float32)

        iterator = enumerate(queries)
        if show_progress:
            iterator = tqdm(iterator, total=n, desc="Retrieval features")

        for i, query in iterator:
            features[i] = self.extract_features(query)

        return features

    @staticmethod
    def get_retrieval_feature_names() -> List[str]:
        """Return human-readable names for the 10 retrieval features."""
        return [
            "vec_mean_sim", "vec_max_sim", "vec_min_sim",
            "vec_std_sim", "vec_high_conf_frac",
            "graph_entity_coverage", "graph_max_degree_norm",
            "graph_num_matched_norm",
            "comp_high_vec_conf", "comp_high_graph_cov",
        ]


def augment_features(
    base_features: np.ndarray,
    retrieval_features: np.ndarray,
) -> np.ndarray:
    """
    Concatenate base (399d) and retrieval (10d) features -> 409d.

    Args:
        base_features: shape (N, 399)
        retrieval_features: shape (N, 10)

    Returns:
        np.ndarray of shape (N, 409)
    """
    assert base_features.shape[0] == retrieval_features.shape[0], (
        f"Row mismatch: {base_features.shape[0]} vs {retrieval_features.shape[0]}"
    )
    return np.concatenate([base_features, retrieval_features], axis=1)


# ------------------------------------------------------------------ #
# Graph cache persistence
# ------------------------------------------------------------------ #

def save_graph_cache(graph_rag: GraphRAG, cache_path: str):
    """Serialize GraphRAG state to disk for fast reload."""
    state = {
        "graph": graph_rag.graph,
        "chunks": graph_rag.chunks,
        "triplet_chunks": dict(graph_rag.triplet_chunks),
        "entity_index": dict(graph_rag.entity_index),
        "communities": graph_rag.communities,
        "entity_to_community": graph_rag.entity_to_community,
        "community_reports": graph_rag.community_reports,
        "entity_descriptions": graph_rag.entity_descriptions,
        "_word_to_entities": (
            dict(graph_rag._word_to_entities)
            if hasattr(graph_rag, "_word_to_entities")
            else {}
        ),
    }
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Graph cache saved to: {cache_path}")


def load_graph_cache(graph_rag: GraphRAG, cache_path: str) -> bool:
    """Load GraphRAG state from disk cache. Returns True if successful."""
    path = Path(cache_path)
    if not path.exists():
        return False

    with open(path, "rb") as f:
        state = pickle.load(f)

    graph_rag.graph = state["graph"]
    graph_rag.chunks = state["chunks"]
    graph_rag.triplet_chunks = state["triplet_chunks"]
    graph_rag.entity_index = state["entity_index"]
    graph_rag.communities = state["communities"]
    graph_rag.entity_to_community = state["entity_to_community"]
    graph_rag.community_reports = state["community_reports"]
    graph_rag.entity_descriptions = state["entity_descriptions"]
    graph_rag._word_to_entities = state.get("_word_to_entities", {})

    print(f"Graph cache loaded from: {cache_path} "
          f"({graph_rag.graph.number_of_nodes()} entities, "
          f"{graph_rag.graph.number_of_edges()} edges)")
    return True
